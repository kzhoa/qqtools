"""First-Fit k-way queue selector, Gather enforcement, and emptiness proofs."""

from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ...kernel import policies as _policies
from .. import coverage, dependencies, observation
from . import inspect as _inspect
from . import layout
from .index import ReadyIndex, ReadyOwnerManifest

_BestCandidate = tuple[int, int, int, str, str]
LaneLiteral = Literal["gpu", "cpu"]
QuiescenceMode = Literal["binding_dormancy", "idle_job_probe", "scheduling_readiness", "normal"]
QuiescenceVerdict = Literal["quiescent", "active", "unresolved"]
MAX_CONTINUATION_BYTES: Final[int] = 4_096

_INDEX_UNAVAILABLE = coverage.ProjectionReasonCode.INDEX_UNAVAILABLE
_VECTOR_CHANGED = coverage.ProjectionReasonCode.VECTOR_CHANGED
_BUDGET_EXHAUSTED = coverage.ProjectionReasonCode.BUDGET_EXHAUSTED
_LANES: Final[frozenset[str]] = frozenset({"gpu", "cpu"})
_QUIESCENCE_MODES: Final[frozenset[str]] = frozenset(
    {"binding_dormancy", "idle_job_probe", "scheduling_readiness", "normal"}
)
_QUIESCENCE_VERDICTS: Final[frozenset[str]] = frozenset({"quiescent", "active", "unresolved"})
_SELECTION_OUTCOME_TYPES: Final = (
    kernel.Selected,
    kernel.Exhausted,
    kernel.BudgetExhausted,
    kernel.NoFreeCapacity,
    kernel.RepairRequired,
    kernel.Unresolved,
)
_PASSTHROUGH_ERRORS = _inspect.PASS_ERR
_READ_ERRORS = _inspect.RERR
_GATHER_BLOCKING_STATES: Final[frozenset[kernel.GatherPolicyState]] = frozenset(
    {
        kernel.GatherPolicyState.ACCUMULATING,
        kernel.GatherPolicyState.LOCAL_QUOTA_DRAINING,
        kernel.GatherPolicyState.EXTERNAL_VRAM_SUSPENDED,
    }
)


def _validate_lane(val: object) -> LaneLiteral:
    if type(val) is not str or val not in _LANES:
        raise kernel.ValidationError("invalid_lane", f"lane must be 'gpu' or 'cpu', got {val!r}.")
    return "gpu" if val == "gpu" else "cpu"


def _check_proof(proof: coverage.CoverageProof) -> None:
    if type(proof) is not coverage.CoverageProof or proof.vector.domain != "ready":
        raise kernel.ValidationError("invalid_coverage_proof", "Expected ready-domain CoverageProof.")
    expected = coverage.compute_coverage_proof_digest(proof.project_id, proof.vector, proof.extra_prereq_scopes)
    if proof.proof_digest != expected:
        raise kernel.ValidationError("invalid_proof_digest", "CoverageProof proof_digest mismatch.")
    if not proof.vector.is_clean() or any(not e.is_clean() for e in proof.extra_prereq_scopes):
        raise kernel.ValidationError("dirty_coverage_proof", "CoverageProof must be clean across all scopes.")


def _check_waiting_pins(
    proof: coverage.CoverageProof | None,
    waiting_tasks: tuple[kernel.TaskId, ...],
    pinned_scopes: tuple[kernel.ScopeKey, ...],
) -> None:
    if waiting_tasks and not pinned_scopes:
        raise kernel.ValidationError("waiting_without_pinned_scopes", "Skipped waiting tasks need pinned obs scopes.")
    covered = set() if proof is None else {e.scope_key for e in proof.extra_prereq_scopes}
    missing = [sk.value for sk in pinned_scopes if sk not in covered]
    if missing:
        raise kernel.ValidationError("unpinned_prereq_scopes", f"Missing prereq scopes: {missing}.")


def _normalize_waiting_and_hint(
    obj: Any, hint_field: str
) -> tuple[tuple[kernel.TaskId, ...], tuple[kernel.ScopeKey, ...]]:
    waiting = tuple(sorted(set(obj.skipped_dependencies_waiting)))
    pinned = tuple(sorted(set(obj.pinned_prereq_scopes)))
    object.__setattr__(obj, "skipped_dependencies_waiting", waiting)
    object.__setattr__(obj, "pinned_prereq_scopes", pinned)
    raw = getattr(obj, hint_field)
    if raw is not None and not isinstance(raw, Mapping):
        raise kernel.ValidationError("invalid_mapping", f"{hint_field} must be a Mapping or None.")
    frozen = None if raw is None else _storage.freeze_json_value(raw, field_name=hint_field)
    object.__setattr__(obj, hint_field, frozen)
    return waiting, pinned


def _unverified_envelope(
    code: coverage.ProjectionReasonCode,
    scopes: Sequence[kernel.ScopeKey] = (),
    verdict: kernel.ProofVerdict = kernel.ProofVerdict.UNVERIFIED,
) -> coverage.CoverageEnvelope:
    return coverage.CoverageEnvelope(
        coverage.CoverageState.UNVERIFIED,
        verdict,
        code.to_ref(),
        tuple(sorted(set(scopes))),
    )


def compute_primary_emptiness_witness_digest(
    *,
    lane: LaneLiteral,
    machine_name: kernel.MachineName,
    coverage_proof: coverage.CoverageProof,
    min_aggregation_needed: int | None,
    min_exceeded_visible_needed: int | None,
    limit_blocked_group_usage: Mapping[str, int],
) -> kernel.Digest:
    """Compute canonical SHA-256 digest for ``PrimaryEmptinessWitness`` via ``storage.codec``."""
    doc = {
        "schema_version": 1,
        "lane": lane,
        "machine_name": machine_name.value,
        "proof_digest": coverage_proof.proof_digest.value,
        "vector_revisions": {e.scope_key.value: e.rev for e in coverage_proof.vector.all_entries()},
        "extra_prereq_revisions": {e.scope_key.value: e.rev for e in coverage_proof.extra_prereq_scopes},
        "min_aggregation_needed": min_aggregation_needed,
        "min_exceeded_visible_needed": min_exceeded_visible_needed,
        "limit_blocked_group_usage": dict(sorted(limit_blocked_group_usage.items())),
    }
    return kernel.Digest(_storage.canonical_json_digest(doc))


@dataclass(frozen=True, slots=True)
class PrimaryEmptinessWitness:
    """Verified empty-primary proof bound to a clean two-phase ``CoverageProof``."""

    lane: LaneLiteral
    machine_name: kernel.MachineName
    coverage_proof: coverage.CoverageProof
    min_aggregation_needed: int | None
    min_exceeded_visible_needed: int | None
    limit_blocked_group_usage: Mapping[str, int]
    witness_digest: kernel.Digest

    def __post_init__(self) -> None:
        object.__setattr__(self, "lane", _validate_lane(self.lane))
        if type(self.machine_name) is not kernel.MachineName:
            raise kernel.ValidationError("invalid_machine_name", "Expected MachineName.")
        _check_proof(self.coverage_proof)
        for field_name in ("min_aggregation_needed", "min_exceeded_visible_needed"):
            val = getattr(self, field_name)
            if val is not None:
                kernel.require_strict_int(val, field_name, min_value=1)
        raw = self.limit_blocked_group_usage
        if not isinstance(raw, Mapping):
            raise kernel.ValidationError("invalid_limit_blocked_group_usage", "Expected Mapping[str, int].")
        frozen = {
            kernel.GroupName(group).value: kernel.require_strict_int(usage, group, min_value=0)
            for group, usage in sorted(raw.items())
        }
        object.__setattr__(self, "limit_blocked_group_usage", MappingProxyType(frozen))
        expected = compute_primary_emptiness_witness_digest(
            lane=self.lane,
            machine_name=self.machine_name,
            coverage_proof=self.coverage_proof,
            min_aggregation_needed=self.min_aggregation_needed,
            min_exceeded_visible_needed=self.min_exceeded_visible_needed,
            limit_blocked_group_usage=frozen,
        )
        if type(self.witness_digest) is not kernel.Digest or self.witness_digest != expected:
            raise kernel.ValidationError("witness_digest_mismatch", "PrimaryEmptinessWitness digest mismatch.")

    def _entries(self) -> tuple[coverage.ScopeVectorEntry, ...]:
        return (*self.coverage_proof.vector.all_entries(), *self.coverage_proof.extra_prereq_scopes)

    @property
    def verified_scopes(self) -> tuple[kernel.ScopeKey, ...]:
        return tuple(e.scope_key for e in self._entries())

    @property
    def verified_revisions(self) -> Mapping[str, int]:
        return MappingProxyType({e.scope_key.value: e.rev for e in self._entries()})


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Outcome of ``QueueEngine.select_next`` with proof and prerequisite-pinning guarantees."""

    outcome: kernel.SelectionOutcome
    coverage_proof: coverage.CoverageProof | None = None
    coverage: coverage.CoverageEnvelope | None = None
    gather_decision: kernel.GatherPolicyDecision | None = None
    skipped_dependencies_waiting: tuple[kernel.TaskId, ...] = ()
    pinned_prereq_scopes: tuple[kernel.ScopeKey, ...] = ()
    maintenance_hint: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if type(self.outcome) not in _SELECTION_OUTCOME_TYPES:
            raise kernel.ValidationError(
                "invalid_selection_outcome",
                f"Invalid outcome: {type(self.outcome).__name__}.",
            )
        waiting, pinned = _normalize_waiting_and_hint(self, "maintenance_hint")
        if self.coverage_proof is not None:
            _check_proof(self.coverage_proof)
        if isinstance(self.outcome, kernel.Exhausted):
            if self.coverage_proof is None:
                raise kernel.ValidationError("exhausted_without_proof", "Exhausted requires a verified CoverageProof.")
            _check_waiting_pins(self.coverage_proof, waiting, pinned)


@dataclass(frozen=True, slots=True)
class PrimaryDemandResult:
    """Outcome of ``QueueEngine.probe_primary_demand``."""

    state: kernel.PrimaryDemandState
    lane: LaneLiteral
    machine_name: kernel.MachineName
    witness: PrimaryEmptinessWitness | None = None
    coverage_proof: coverage.CoverageProof | None = None
    coverage: coverage.CoverageEnvelope | None = None
    blocking_task_id: kernel.TaskId | None = None
    gather_decision: kernel.GatherPolicyDecision | None = None
    skipped_dependencies_waiting: tuple[kernel.TaskId, ...] = ()
    pinned_prereq_scopes: tuple[kernel.ScopeKey, ...] = ()
    next_continuation: Mapping[str, object] | None = None
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.state) is not kernel.PrimaryDemandState or type(self.machine_name) is not kernel.MachineName:
            raise kernel.ValidationError("invalid_primary_demand", "Invalid state or machine_name.")
        object.__setattr__(self, "lane", _validate_lane(self.lane))
        waiting, pinned = _normalize_waiting_and_hint(self, "next_continuation")
        if self.state is kernel.PrimaryDemandState.NO_PRIMARY_DEMAND:
            if not self.witness or (self.witness.lane, self.witness.machine_name) != (self.lane, self.machine_name):
                raise kernel.ValidationError("missing_emptiness_witness", "Valid matching witness required.")
            if self.coverage_proof is None:
                object.__setattr__(self, "coverage_proof", self.witness.coverage_proof)
            elif self.coverage_proof != self.witness.coverage_proof:
                raise kernel.ValidationError("witness_proof_mismatch", "coverage_proof differs from witness.")
            _check_waiting_pins(self.witness.coverage_proof, waiting, pinned)
        elif self.witness is not None:
            raise kernel.ValidationError("unexpected_emptiness_witness", "Witness forbidden unless NO_PRIMARY_DEMAND.")


@dataclass(frozen=True, slots=True)
class QuiescenceProbeResult:
    """Outcome of ``QueueEngine.probe_quiescence`` across GPU and CPU lanes."""

    mode: QuiescenceMode
    state: QuiescenceVerdict
    quiescent: bool
    has_runnable_candidate: bool
    has_primary_demand: bool
    gather_blocked: bool
    gather_infeasible: bool
    coverage_proof: coverage.CoverageProof | None = None
    coverage: coverage.CoverageEnvelope | None = None
    blocking_lanes: tuple[LaneLiteral, ...] = ()
    gather_decision: kernel.GatherPolicyDecision | None = None
    skipped_dependencies_waiting: tuple[kernel.TaskId, ...] = ()
    pinned_prereq_scopes: tuple[kernel.ScopeKey, ...] = ()
    next_continuation: Mapping[str, object] | None = None
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        if self.mode not in _QUIESCENCE_MODES or self.state not in _QUIESCENCE_VERDICTS:
            raise kernel.ValidationError(
                "invalid_quiescence_args", f"Invalid mode/state: {self.mode!r}/{self.state!r}."
            )
        kernel.require_strict_bool(self.quiescent, "quiescent")
        if self.quiescent != (self.state == "quiescent"):
            raise kernel.ValidationError("quiescent_state_mismatch", "quiescent must match state == 'quiescent'.")
        waiting, pinned = _normalize_waiting_and_hint(self, "next_continuation")
        if self.quiescent:
            if self.coverage_proof is None or self.has_runnable_candidate:
                raise kernel.ValidationError(
                    "invalid_quiescent_result", "quiescent needs proof and no runnable candidate."
                )
            _check_waiting_pins(self.coverage_proof, waiting, pinned)


_HEAP_ENTRY: Final[int] = 0
_HEAP_PAGE: Final[int] = 1


def _prereqs_digest(prereqs: Sequence[kernel.TaskId]) -> str:
    return _storage.canonical_json_digest([pid.value for pid in prereqs])


def _obs_versions_digest(obs_versions: Mapping[str, tuple[str, int]]) -> str:
    return _storage.canonical_json_digest({k: [inc, rev] for k, (inc, rev) in sorted(obs_versions.items())})


@dataclass(slots=True)
class _OwnerContext:
    scope_key: kernel.ScopeKey
    owner_key: str
    admission_role: kernel.AdmissionRole
    role_rank: int
    group: project.GroupAggregate | None
    worker_entry: project.GroupWorkerEntry | None
    manifest: ReadyOwnerManifest | None


def _owner_group_priority(owner_ctx: _OwnerContext) -> kernel.GroupPriority:
    return owner_ctx.group.priority if owner_ctx.group is not None else kernel.GroupPriority.NORMAL


@dataclass(slots=True)
class _BucketCursor:
    owner_ctx: _OwnerContext
    owner_idx: int
    bucket_name: str
    meta: layout.BucketMeta
    page_idx: int
    entries: tuple[layout.BucketEntry, ...] | None = None
    entry_idx: int = 0


@dataclass(frozen=True, slots=True)
class _PendingDep:
    task_key: kernel.SelectionKey
    bucket_key: str
    bucket_rev: int
    task_id: str
    task_rev: int
    ready_generation: int
    next_index: int
    prereq_count: int
    prereqs_digest: str
    gate_state: str
    obs_versions_digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "task_key": list(self.task_key),
            "bucket_key": self.bucket_key,
            "bucket_rev": self.bucket_rev,
            "task_id": self.task_id,
            "task_rev": self.task_rev,
            "ready_generation": self.ready_generation,
            "next_index": self.next_index,
            "prereq_count": self.prereq_count,
            "prereqs_digest": self.prereqs_digest,
            "gate_state": self.gate_state,
            "obs_versions_digest": self.obs_versions_digest,
        }


@dataclass(frozen=True, slots=True)
class _ScanOptions:
    free_gpu_capacity: int
    free_cpu_capacity: int
    max_task_hydrations: int | None
    max_page_reads: int | None
    allow_borrow: bool
    stop_on_runnable: bool
    stop_on_primary_demand: bool
    budget: kernel.WorkBudget | None = None


@dataclass(slots=True)
class _ScanState:
    waiting_task_ids: set[kernel.TaskId]
    pinned_prereq_entries: dict[kernel.ScopeKey, coverage.ScopeVectorEntry]
    observed_prereq_entries: dict[kernel.ScopeKey, coverage.ScopeVectorEntry]
    limit_blocked_group_usage: dict[str, int]
    checked_prereq_entries: dict[kernel.ScopeKey, coverage.ScopeVectorEntry] | None = None
    hydrations: int = 0
    page_reads: int = 0
    min_aggregation_needed: int | None = None
    min_exceeded_visible_needed: int | None = None
    budget_hit: bool = False
    last_key: kernel.SelectionKey | None = None
    pending_dep: _PendingDep | None = None
    gather_pending_dep: _PendingDep | None = None
    page_hints: dict[str, tuple[int, int, str]] | None = None
    failure_envelope: coverage.CoverageEnvelope | None = None
    owner_offset: int | None = None
    owner_batch_end: int | None = None
    owner_vector_digest: str | None = None
    best_candidate: _BestCandidate | None = None
    gather_blocked: bool = False

    def note_waiting(self, task_id: kernel.TaskId, scope_keys: Sequence[kernel.ScopeKey]) -> None:
        self.waiting_task_ids.add(task_id)
        for scope_key in scope_keys:
            self.pinned_prereq_entries[scope_key] = self.observed_prereq_entries[scope_key]

    def note_checked_prereqs(self, scope_keys: Sequence[kernel.ScopeKey]) -> None:
        if not scope_keys:
            return
        if self.checked_prereq_entries is None:
            self.checked_prereq_entries = {}
        for scope_key in scope_keys:
            if scope_key in self.observed_prereq_entries:
                self.checked_prereq_entries[scope_key] = self.observed_prereq_entries[scope_key]

    def continuation(self, *, max_bytes: int = MAX_CONTINUATION_BYTES) -> dict[str, object] | None:
        if not self.budget_hit:
            return None
        if (
            self.last_key is None
            and self.pending_dep is None
            and self.gather_pending_dep is None
            and self.owner_offset is None
            and self.best_candidate is None
        ):
            return None
        out: dict[str, object] = {}
        if self.owner_offset is not None:
            out["owner_offset"] = self.owner_offset
        if self.owner_batch_end is not None:
            out["owner_batch_end"] = self.owner_batch_end
        if self.owner_vector_digest is not None:
            out["owner_vector_digest"] = self.owner_vector_digest
        if self.best_candidate is not None:
            out["best_candidate"] = list(self.best_candidate)
        if self.gather_blocked:
            out["gather_blocked"] = True
        if self.min_aggregation_needed is not None:
            out["min_aggregation_needed"] = self.min_aggregation_needed
        if self.min_exceeded_visible_needed is not None:
            out["min_exceeded_visible_needed"] = self.min_exceeded_visible_needed
        if self.limit_blocked_group_usage:
            out["limit_blocked_group_usage"] = dict(sorted(self.limit_blocked_group_usage.items()))
        if self.last_key is not None:
            out["after_key"] = list(self.last_key)
        if self.pending_dep is not None:
            out["pending_dep"] = self.pending_dep.to_dict()
        if self.gather_pending_dep is not None:
            out["gather_pending_dep"] = self.gather_pending_dep.to_dict()
        if self.page_hints:
            out["page_hints"] = {key: list(value) for key, value in sorted(self.page_hints.items())}
        waiting_sorted = sorted(tid.value for tid in self.waiting_task_ids)
        if waiting_sorted:
            out["waiting_task_ids"] = waiting_sorted
        if self.pinned_prereq_entries:
            out["pinned_prereq_versions"] = {
                scope_key.value: [entry.incarnation, entry.rev]
                for scope_key, entry in sorted(self.pinned_prereq_entries.items())
            }
        if len(_storage.canonical_json_bytes(out, record_type="candidates_cursor")) <= max_bytes:
            return out
        if waiting_sorted:
            lo, hi, best = 0, len(waiting_sorted), 0
            while lo <= hi:
                mid = (lo + hi) // 2
                if mid > 0:
                    out["waiting_task_ids"] = waiting_sorted[:mid]
                else:
                    out.pop("waiting_task_ids", None)
                if len(_storage.canonical_json_bytes(out, record_type="candidates_cursor")) <= max_bytes:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best > 0:
                out["waiting_task_ids"] = waiting_sorted[:best]
                return out
            out.pop("waiting_task_ids", None)
            if len(_storage.canonical_json_bytes(out, record_type="candidates_cursor")) <= max_bytes:
                return out
        if "page_hints" in out:
            out.pop("page_hints", None)
            if len(_storage.canonical_json_bytes(out, record_type="candidates_cursor")) <= max_bytes:
                return out
        if "limit_blocked_group_usage" in out:
            out.pop("limit_blocked_group_usage", None)
            if len(_storage.canonical_json_bytes(out, record_type="candidates_cursor")) <= max_bytes:
                return out
        raise kernel.ValidationError(
            "continuation_too_large",
            f"Continuation exceeds maximum serialized size of {max_bytes} bytes.",
        )


@dataclass(slots=True)
class _ScanOutcome:
    candidate: kernel.Candidate | None
    demand_task_id: kernel.TaskId | None
    gather_decision: kernel.GatherPolicyDecision | None
    coverage_proof: coverage.CoverageProof | None
    coverage_envelope: coverage.CoverageEnvelope
    scan_state: _ScanState
    gather_blocked: bool


def _parse_task_key(raw: object, label: str) -> kernel.SelectionKey:
    if type(raw) not in (list, tuple) or len(raw) != 4:
        raise kernel.ValidationError("invalid_continuation", f"{label} must be a 4-item sequence.")
    role_rank = kernel.require_strict_int(raw[0], f"{label}[0]", min_value=0, max_value=1)
    priority_band = kernel.require_strict_int(raw[1], f"{label}[1]", min_value=0, max_value=3)
    queue_rank = kernel.require_strict_int(raw[2], f"{label}[2]")
    return (role_rank, priority_band, queue_rank, kernel.TaskId(raw[3]).value)


def _parse_obs_versions(raw: object, label: str) -> dict[str, tuple[str, int]]:
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError("invalid_continuation", f"{label} must be a mapping.")
    obs_versions: dict[str, tuple[str, int]] = {}
    for key, val in raw.items():
        if type(val) not in (list, tuple) or len(val) != 2:
            raise kernel.ValidationError("invalid_continuation", f"Invalid {label}[{key}] entry.")
        scope = kernel.ScopeKey(key).value
        inc = kernel.Incarnation(val[0]).value
        rev = kernel.require_strict_int(val[1], f"{label}[{key}][1]", min_value=0)
        obs_versions[scope] = (inc, rev)
    return obs_versions


def _parse_pending_dep(raw: object) -> _PendingDep | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError("invalid_continuation", "pending_dep must be a mapping.")
    task_key = _parse_task_key(raw.get("task_key"), "pending_dep.task_key")
    bucket_key = raw.get("bucket_key")
    if type(bucket_key) is not str or not bucket_key:
        raise kernel.ValidationError("invalid_continuation", "pending_dep.bucket_key must be a non-empty str.")
    bucket_rev = kernel.require_strict_int(raw.get("bucket_rev"), "pending_dep.bucket_rev", min_value=0)
    task_id = kernel.TaskId(raw.get("task_id")).value
    task_rev = kernel.require_strict_int(raw.get("task_rev"), "pending_dep.task_rev", min_value=0)
    ready_gen = kernel.require_strict_int(raw.get("ready_generation"), "pending_dep.ready_generation", min_value=1)
    prereq_count = kernel.require_strict_int(raw.get("prereq_count"), "pending_dep.prereq_count", min_value=1)
    next_index = kernel.require_strict_int(
        raw.get("next_index"), "pending_dep.next_index", min_value=0, max_value=prereq_count
    )
    prereqs_digest = raw.get("prereqs_digest")
    if type(prereqs_digest) is not str or not prereqs_digest:
        raise kernel.ValidationError("invalid_continuation", "pending_dep.prereqs_digest must be a non-empty str.")
    gate_state = raw.get("gate_state")
    try:
        if type(gate_state) is not str:
            raise ValueError("not str")
        kernel.DependencyGateState(gate_state)
    except ValueError as exc:
        raise kernel.ValidationError(
            "invalid_continuation", f"Invalid pending_dep.gate_state: {gate_state!r}."
        ) from exc
    obs_versions_digest = raw.get("obs_versions_digest")
    if type(obs_versions_digest) is not str or not obs_versions_digest:
        raise kernel.ValidationError("invalid_continuation", "pending_dep.obs_versions_digest must be a non-empty str.")
    return _PendingDep(
        task_key,
        bucket_key,
        bucket_rev,
        task_id,
        task_rev,
        ready_gen,
        next_index,
        prereq_count,
        prereqs_digest,
        gate_state,
        obs_versions_digest,
    )


def _parse_page_hints(raw: object) -> dict[str, tuple[int, int, str]]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError("invalid_continuation", "page_hints must be a mapping.")
    hints: dict[str, tuple[int, int, str]] = {}
    for key, val in raw.items():
        if type(key) is not str or not key or type(val) not in (list, tuple) or len(val) != 3:
            raise kernel.ValidationError("invalid_continuation", "Invalid page_hints entry.")
        rev = kernel.require_strict_int(val[0], "page_hints.rev", min_value=0)
        qrank = kernel.require_strict_int(val[1], "page_hints.queue_rank")
        tid = kernel.TaskId(val[2]).value
        hints[key] = (rev, qrank, tid)
    return hints


def _scan_digest(
    vector: coverage.CoverageVector,
    machine: kernel.MachineView,
    lanes: frozenset[str],
    usage: Mapping[kernel.GroupName, int],
    options: _ScanOptions,
) -> str:
    """A skipped prefix is valid only for the same Ready vector and admission inputs."""
    payload = [
        [
            e.scope_key.value,
            e.incarnation,
            e.rev,
            e.view_root,
            None if e.view_root_digest is None else e.view_root_digest.value,
        ]
        for e in sorted(vector.all_entries(), key=lambda x: x.scope_key.value)
    ]
    inputs: dict[str, Any] = {
        "order_v2": True,
        "owners": payload,
        "machine": machine.machine_name.value,
        "lanes": sorted(lanes),
        "borrow": options.allow_borrow,
        "runnable": options.stop_on_runnable,
        "primary": options.stop_on_primary_demand,
    }
    if "cpu" in lanes:
        inputs["cpu"] = [machine.is_lane_capacity_known("cpu"), options.free_cpu_capacity]
    if "gpu" in lanes:
        inputs["gpu"] = [
            machine.is_lane_capacity_known("gpu"),
            options.free_gpu_capacity,
            *kernel.compute_usable_gpus(machine),
        ]
        inputs["usage"] = {group.value: used for group, used in usage.items() if used}
        if machine.provisional_offer_deducted and machine.provisional_offer_task_id is not None:
            inputs["offer"] = [machine.provisional_offer_task_id.value, machine.provisional_offer_gpus]
    return _storage.canonical_json_digest(inputs)


def _parse_continuation(
    continuation: Mapping[str, Any] | None,
) -> tuple[
    kernel.SelectionKey | None,
    dict[str, tuple[int, int, str]],
    _PendingDep | None,
    _PendingDep | None,
    tuple[kernel.TaskId, ...],
    dict[kernel.ScopeKey, tuple[str, int]],
    int,
    int | None,
    str | None,
    _BestCandidate | None,
    int | None,
    int | None,
    dict[str, int],
    bool,
]:
    if continuation is None:
        return None, {}, None, None, (), {}, 0, None, None, None, None, None, {}, False
    if not isinstance(continuation, Mapping):
        raise kernel.ValidationError("invalid_continuation", "continuation must be a mapping.")
    try:
        _storage.canonical_json_bytes(continuation, max_bytes=MAX_CONTINUATION_BYTES, record_type="candidates_cursor")
    except (_storage.RecordSizeError, _storage.StrictJsonError) as exc:
        raise kernel.ValidationError(
            "invalid_continuation", f"Continuation exceeds limit or is invalid: {exc}"
        ) from exc
    raw_after = continuation.get("after_key")
    after_key = None if raw_after is None else _parse_task_key(raw_after, "after_key")
    page_hints = _parse_page_hints(continuation.get("page_hints"))
    pending_dep = _parse_pending_dep(continuation.get("pending_dep"))
    gather_pending_dep = _parse_pending_dep(continuation.get("gather_pending_dep"))
    raw_waiting = continuation.get("waiting_task_ids")
    if raw_waiting is None:
        waiting_ids: tuple[kernel.TaskId, ...] = ()
    elif type(raw_waiting) in (list, tuple):
        waiting_ids = tuple(kernel.TaskId(item) for item in raw_waiting)
    else:
        raise kernel.ValidationError("invalid_continuation", "waiting_task_ids must be a sequence.")
    raw_pinned = continuation.get("pinned_prereq_versions")
    pinned_versions = (
        {}
        if raw_pinned is None
        else {kernel.ScopeKey(k): v for k, v in _parse_obs_versions(raw_pinned, "pinned_prereq_versions").items()}
    )
    if waiting_ids and not pinned_versions:
        raise kernel.ValidationError("invalid_continuation", "waiting_task_ids requires pinned_prereq_versions.")
    raw_owner_offset = continuation.get("owner_offset")
    owner_offset = (
        0 if raw_owner_offset is None else kernel.require_strict_int(raw_owner_offset, "owner_offset", min_value=0)
    )
    raw_owner_batch_end = continuation.get("owner_batch_end")
    owner_batch_end = (
        None
        if raw_owner_batch_end is None
        else kernel.require_strict_int(raw_owner_batch_end, "owner_batch_end", min_value=owner_offset)
    )
    raw_ovd = continuation.get("owner_vector_digest")
    if raw_ovd is not None and (type(raw_ovd) is not str or not raw_ovd):
        raise kernel.ValidationError("invalid_continuation", "owner_vector_digest must be a non-empty str.")
    raw_best = continuation.get("best_candidate")
    best_candidate: _BestCandidate | None = None
    if raw_best is not None:
        if type(raw_best) not in (list, tuple) or len(raw_best) != 5:
            raise kernel.ValidationError("invalid_continuation", "best_candidate must be a 5-item sequence.")
        role_rank, priority_band, queue_rank, tid_val = _parse_task_key(raw_best[:4], "best_candidate")
        scope_val = kernel.ScopeKey(raw_best[4]).value
        best_candidate = (role_rank, priority_band, queue_rank, tid_val, scope_val)
    raw_min_agg = continuation.get("min_aggregation_needed")
    min_agg = (
        None if raw_min_agg is None else kernel.require_strict_int(raw_min_agg, "min_aggregation_needed", min_value=0)
    )
    raw_min_exc = continuation.get("min_exceeded_visible_needed")
    min_exc = (
        None
        if raw_min_exc is None
        else kernel.require_strict_int(raw_min_exc, "min_exceeded_visible_needed", min_value=0)
    )
    raw_lb = continuation.get("limit_blocked_group_usage")
    limit_blocked: dict[str, int] = {}
    if raw_lb is not None:
        if not isinstance(raw_lb, Mapping):
            raise kernel.ValidationError("invalid_continuation", "limit_blocked_group_usage must be a mapping.")
        for k, v in raw_lb.items():
            if type(k) is not str or not k:
                raise kernel.ValidationError(
                    "invalid_continuation", "limit_blocked_group_usage keys must be non-empty str."
                )
            limit_blocked[k] = kernel.require_strict_int(v, f"limit_blocked_group_usage[{k}]", min_value=0)
    raw_gb = continuation.get("gather_blocked", False)
    gather_blocked = kernel.require_strict_bool(raw_gb, "gather_blocked")
    return (
        after_key,
        page_hints,
        pending_dep,
        gather_pending_dep,
        waiting_ids,
        pinned_versions,
        owner_offset,
        owner_batch_end,
        raw_ovd,
        best_candidate,
        min_agg,
        min_exc,
        limit_blocked,
        gather_blocked,
    )


def _lane_capacities(machine_view: kernel.MachineView, lane: str, cap: int) -> tuple[int, int]:
    free_gpus = (
        min(cap, kernel.compute_usable_gpus(machine_view)[2])
        if (lane == "gpu" and machine_view.is_lane_capacity_known("gpu"))
        else 0
    )
    free_cpus = (
        min(cap, machine_view.unreserved_cpu_capacity)
        if (lane == "cpu" and machine_view.is_lane_capacity_known("cpu"))
        else 0
    )
    return free_gpus, free_cpus


def _admit_hydration_budget(
    budget: kernel.WorkBudget | None,
    scan_state: _ScanState,
) -> tuple[bool, kernel.BudgetReservation | None]:
    if budget is None:
        return True, None
    snap = budget.snapshot()
    if snap.items_consumed >= budget.policy.items_limit:
        scan_state.budget_hit = True
        return False, None
    res = budget.reserve(max_operations=1)
    if res is None:
        scan_state.budget_hit = True
        return False, None
    return True, res


def _finish_hydration_budget(
    budget: kernel.WorkBudget | None,
    res: kernel.BudgetReservation | None,
    *,
    consume_item: bool = True,
) -> None:
    if res is not None:
        res.commit(actual_operations=1)
        if consume_item:
            assert budget is not None
            budget.consume_item()


class QueueEngine:
    """Zero-write unified queue selector, emptiness prover, and read-only inspector."""

    def __init__(
        self,
        ready_index: ReadyIndex,
        *,
        obs_query_store: observation.ObservationQueryStore | None = None,
        dependency_index: dependencies.DependencyIndex | None = None,
        verifier: coverage.CoverageVerifier | None = None,
        reader: project.ProjectTruthReader | None = None,
        storage: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
    ) -> None:
        if not isinstance(ready_index, ReadyIndex):
            raise kernel.ValidationError("invalid_ready_index", "Expected ReadyIndex instance.")
        self._ready_index = ready_index
        self._layout = ready_index.layout
        self._storage = storage or _storage.DurableStore()
        self._locks = locks or project.ProjectLockManager(self._layout)
        self._obs_query_store = obs_query_store
        self._dependency_index = dependency_index
        self._project_id_cache: kernel.ProjectId | None = None
        self._reader = reader or project.ProjectTruthReader(
            self._layout,
            storage=self._storage,
            locks=self._locks,
            project_id_resolver=self._project_id,
        )
        self._verifier = verifier

    def _project_id(self) -> kernel.ProjectId:
        if self._project_id_cache is None:
            self._project_id_cache = self._reader.read_project_identity().project_id
        return self._project_id_cache

    def _get_verifier(self) -> coverage.CoverageVerifier:
        if self._verifier is None:
            self._verifier = coverage.CoverageVerifier(
                self._layout,
                project_id=self._project_id(),
                reader=self._reader,
                storage=self._storage,
                locks=self._locks.hierarchy,
            )
        return self._verifier

    def _capture_ready_vector(
        self,
        owner_scopes: Sequence[kernel.ScopeKey],
        extra_scopes: Sequence[kernel.ScopeKey] = (),
    ) -> tuple[coverage.CoverageVector | None, coverage.CoverageEnvelope | None]:
        verifier = self._get_verifier()
        keys = tuple(sorted(set((*owner_scopes, *extra_scopes))))
        status, vector, dirty = verifier.capture_vector("ready", keys, include_catalog=True)
        if status is coverage.CoverageStatus.VERIFIED and vector is not None:
            return vector, None
        if vector is not None:
            return None, verifier.finalize_proof(vector).envelope
        bad_scopes = dirty or keys
        missing_lock = not self._layout.schema_lock_file.exists() or any(
            not coverage.scope_lock_key(self._layout, key).path.exists() for key in bad_scopes
        )
        code = coverage.ProjectionReasonCode.FENCE_LOCK_MISSING if missing_lock else _INDEX_UNAVAILABLE
        return None, _unverified_envelope(code, bad_scopes)

    def _finalize_ready_proof(
        self,
        vector_before: coverage.CoverageVector,
        scan_state: _ScanState,
    ) -> tuple[coverage.CoverageProof | None, coverage.CoverageEnvelope]:
        verifier = self._get_verifier()
        result = verifier.finalize_proof(
            vector_before,
            extra_prereq_scope_keys=tuple(sorted(scan_state.pinned_prereq_entries)),
        )
        if result.verdict is not kernel.ProofVerdict.VERIFIED or result.proof is None:
            return None, result.envelope
        after_map = {entry.scope_key: entry for entry in result.proof.extra_prereq_scopes}
        changed = [
            scope_key
            for scope_key, before_entry in scan_state.pinned_prereq_entries.items()
            if after_map.get(scope_key) != before_entry
        ]
        if scan_state.checked_prereq_entries:
            extra_checked = tuple(
                sorted(
                    scope_key
                    for scope_key in scan_state.checked_prereq_entries
                    if scope_key not in scan_state.pinned_prereq_entries
                )
            )
            if extra_checked:
                status, vector_after, dirty = verifier.capture_vector(
                    "observation",
                    extra_checked,
                    include_catalog=False,
                )
                if status is not coverage.CoverageStatus.VERIFIED or vector_after is None:
                    return None, (
                        verifier.finalize_proof(vector_after).envelope
                        if vector_after
                        else _unverified_envelope(_INDEX_UNAVAILABLE, dirty or extra_checked)
                    )
                checked_after = {entry.scope_key: entry for entry in vector_after.entries}
                for scope_key in extra_checked:
                    before_entry = scan_state.checked_prereq_entries[scope_key]
                    after_entry = checked_after.get(scope_key)
                    if after_entry is None or (after_entry.incarnation, after_entry.rev) != (
                        before_entry.incarnation,
                        before_entry.rev,
                    ):
                        changed.append(scope_key)
        if changed:
            return None, _unverified_envelope(_VECTOR_CHANGED, tuple(sorted(set(changed))), kernel.ProofVerdict.STALE)
        return result.proof, result.envelope

    def _load_owners(
        self,
        scope_keys: Sequence[kernel.ScopeKey],
        machine: kernel.MachineName,
        allow_borrow: bool,
        vector_map: Mapping[kernel.ScopeKey, coverage.ScopeVectorEntry],
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[list[_OwnerContext], coverage.CoverageEnvelope | None]:
        owners, err, _next_idx = self._load_owners_resumable(
            scope_keys, machine, allow_borrow, vector_map, budget=budget, start_index=0
        )
        return owners, err

    def _read_manifest_budgeted(
        self,
        scope_key: kernel.ScopeKey,
        entry: coverage.ScopeVectorEntry,
        budget: kernel.WorkBudget | None,
    ) -> tuple[Any, coverage.CoverageEnvelope | None]:
        if not entry.view_root:
            return None, None
        try:
            manifest = self._ready_index.read_owner_manifest(
                scope_key,
                view_root=entry.view_root,
                view_root_digest=entry.view_root_digest,
                budget=budget,
            )
            return manifest, None
        except coverage.ProjectionUnavailableError as exc:
            if exc.reason is not None and exc.reason.code == _BUDGET_EXHAUSTED.value:
                return None, _unverified_envelope(_BUDGET_EXHAUSTED, (scope_key,))
            raise

    def _load_owners_resumable(
        self,
        scope_keys: Sequence[kernel.ScopeKey],
        machine: kernel.MachineName,
        allow_borrow: bool,
        vector_map: Mapping[kernel.ScopeKey, coverage.ScopeVectorEntry],
        budget: kernel.WorkBudget | None = None,
        *,
        start_index: int = 0,
        end_index: int | None = None,
        reserve_ops: int = 0,
    ) -> tuple[list[_OwnerContext], coverage.CoverageEnvelope | None, int]:
        owners: list[_OwnerContext] = []
        stop_index = len(scope_keys) if end_index is None else min(len(scope_keys), end_index)
        for idx in range(start_index, stop_index):
            scope_key = scope_keys[idx]
            owner_key = layout.owner_key_from_scope_key(scope_key)
            entry = vector_map.get(scope_key)
            if entry is None:
                continue
            group: project.GroupAggregate | None = None
            worker_entry: project.GroupWorkerEntry | None = None
            role = kernel.AdmissionRole.PRIMARY
            if owner_key.startswith("group."):
                group = self._reader.read_group(kernel.GroupName(owner_key[6:]), ensure_durable=False)
                if group is None:
                    # Only inspect manifest when the group aggregate is missing.
                    manifest, m_err = self._read_manifest_budgeted(scope_key, entry, budget)
                    if m_err is not None:
                        return owners, m_err, idx
                    if manifest and manifest.buckets:
                        return [], _unverified_envelope(_INDEX_UNAVAILABLE, (scope_key,)), idx
                    continue
                worker_entry = group.worker_set.get(machine.value)
                if group.dispatch_state != "active" or worker_entry is None or worker_entry.state != "active":
                    continue
                role = (
                    kernel.AdmissionRole.PRIMARY
                    if worker_entry.scheduling_role == "primary"
                    else kernel.AdmissionRole.BORROW
                )
            if role is not kernel.AdmissionRole.PRIMARY and not allow_borrow:
                continue
            if budget is not None and owners and reserve_ops > 0:
                snap = budget.snapshot()
                rem_ops = budget.policy.operations_limit - snap.operations_consumed - snap.operations_reserved
                if rem_ops <= reserve_ops:
                    return owners, _unverified_envelope(_BUDGET_EXHAUSTED, (scope_key,)), idx
            manifest, m_err = self._read_manifest_budgeted(scope_key, entry, budget)
            if m_err is not None:
                return owners, m_err, idx
            owners.append(
                _OwnerContext(
                    scope_key=scope_key,
                    owner_key=owner_key,
                    admission_role=role,
                    role_rank=kernel.admission_role_rank(role),
                    group=group,
                    worker_entry=worker_entry,
                    manifest=manifest,
                )
            )
        return owners, None, stop_index

    def _capture_obs_prereq_scopes(
        self,
        prereq_scopes: tuple[kernel.ScopeKey, ...],
        scan_state: _ScanState,
    ) -> bool:
        verifier = self._get_verifier()
        for scope_key in prereq_scopes:
            if scope_key not in scan_state.observed_prereq_entries:
                status, vector, dirty = verifier.capture_vector("observation", (scope_key,), include_catalog=False)
                if status is not coverage.CoverageStatus.VERIFIED or vector is None or not vector.entries:
                    scan_state.failure_envelope = (
                        verifier.finalize_proof(vector).envelope
                        if vector
                        else _unverified_envelope(_INDEX_UNAVAILABLE, dirty or (scope_key,))
                    )
                    return False
                scan_state.observed_prereq_entries[scope_key] = vector.entries[0]
        return True

    def _hydrate_prereqs(
        self,
        task_key: tuple[int, int, str],
        bucket_key: str,
        bucket_rev: int,
        task_id: str,
        task_rev: int,
        ready_generation: int,
        prereqs: tuple[kernel.TaskId, ...],
        scan_state: _ScanState,
        max_hydrations: int | None,
        *,
        prior_next_index: int = 0,
        prior_gate_state: kernel.DependencyGateState | None = None,
        prior_obs_versions_digest: str | None = None,
        budget: kernel.WorkBudget | None = None,
        consume_item: bool = True,
    ) -> tuple[kernel.DependencyGateState | None, tuple[kernel.ScopeKey, ...]]:
        if not prereqs:
            return kernel.DependencyGateState.READY, ()
        prereq_scopes = tuple(sorted({project.observation_shard_scope_key(pid) for pid in prereqs}))
        if not self._capture_obs_prereq_scopes(prereq_scopes, scan_state):
            return None, prereq_scopes
        current_obs_digest = _obs_versions_digest(
            {
                scope_key.value: (
                    scan_state.observed_prereq_entries[scope_key].incarnation,
                    scan_state.observed_prereq_entries[scope_key].rev,
                )
                for scope_key in prereq_scopes
            }
        )
        if (
            prior_gate_state is not None
            and prior_obs_versions_digest == current_obs_digest
            and 0 <= prior_next_index <= len(prereqs)
        ):
            start_idx = prior_next_index
            gate_state = prior_gate_state
        else:
            start_idx = 0
            gate_state = kernel.DependencyGateState.READY
        p_digest = _prereqs_digest(prereqs)

        def _pause_dep(idx: int) -> None:
            scan_state.pending_dep = _PendingDep(
                task_key=task_key,
                bucket_key=bucket_key,
                bucket_rev=bucket_rev,
                task_id=task_id,
                task_rev=task_rev,
                ready_generation=ready_generation,
                next_index=idx,
                prereq_count=len(prereqs),
                prereqs_digest=p_digest,
                gate_state=gate_state.value,
                obs_versions_digest=current_obs_digest,
            )

        for idx in range(start_idx, len(prereqs)):
            if max_hydrations is not None and scan_state.hydrations >= max_hydrations:
                scan_state.budget_hit = True
                _pause_dep(idx)
                return None, prereq_scopes
            admitted, dep_res = _admit_hydration_budget(budget, scan_state)
            if not admitted:
                _pause_dep(idx)
                return None, prereq_scopes
            scan_state.hydrations += 1
            try:
                status = _inspect.prereq_evidence(prereqs[idx], self._reader).status
            finally:
                _finish_hydration_budget(budget, dep_res, consume_item=consume_item)
            gate_state = _policies.reduce_dependency_gate_state(gate_state, status)
        return gate_state, prereq_scopes

    def _evaluate_dependencies(
        self,
        task: project.TaskAggregate,
        scan_state: _ScanState,
        max_hydrations: int | None,
        *,
        task_key: kernel.SelectionKey | None = None,
        bucket_key: str = "",
        bucket_rev: int = 0,
        budget: kernel.WorkBudget | None = None,
    ) -> tuple[kernel.DependencyGateState | None, tuple[kernel.ScopeKey, ...]]:
        prereqs = _inspect.read_task_prereqs(task, self._reader)
        resolved_key = (
            task_key
            if task_key is not None
            else (
                0,
                layout.bucket_priority_band(kernel.GroupPriority.NORMAL, expedited=task.scheduling.expedited),
                task.scheduling.queue_rank,
                task.task_id.value,
            )
        )
        return self._hydrate_prereqs(
            resolved_key,
            bucket_key,
            bucket_rev,
            task.task_id.value,
            0 if task.rev is None else task.rev.value,
            task.scheduling.ready_generation,
            prereqs,
            scan_state,
            max_hydrations,
            budget=budget,
        )

    def _read_bucket_page(
        self,
        owner_ctx: _OwnerContext,
        ref: coverage.CowPageRef,
    ) -> tuple[layout.BucketEntry, ...]:
        cow = coverage.CowPageStore(
            layout.ready_owner_dir(self._layout, owner_ctx.owner_key),
            project_id=self._project_id(),
            domain="ready",
            scope_key=owner_ctx.scope_key,
            storage=self._storage,
        )
        page = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=layout.READY_PAGE_MAX_BYTES)
        return tuple(layout.BucketEntry.from_dict(item) for item in page.entries)

    def _build_merge_heap(
        self,
        owners: Sequence[_OwnerContext],
        machine: kernel.MachineName,
        lanes: frozenset[str],
        scan_state: _ScanState,
        after_key: kernel.SelectionKey | None,
        page_hints: Mapping[str, tuple[int, int, str]],
    ) -> list[tuple[Any, ...]] | None:
        heap: list[tuple[Any, ...]] = []
        seq = 0
        for owner_idx, owner_ctx in enumerate(owners):
            if after_key is not None and owner_ctx.role_rank < after_key[0]:
                continue
            group_priority = _owner_group_priority(owner_ctx)
            buckets = sorted(owner_ctx.manifest.buckets.items()) if owner_ctx.manifest else ()
            for bucket_name, meta in buckets:
                if meta.address.lane not in lanes or not meta.page_refs:
                    continue
                prefix = layout.stream_priority_prefix(
                    owner_ctx.role_rank, group_priority, expedited=meta.address.expedited
                )
                if after_key is not None and prefix < after_key[:2]:
                    continue
                matched = _inspect.bucket_matches(
                    meta.address.eligibility_key,
                    machine.value,
                    owner_ctx.manifest.subsets,  # type: ignore[union-attr]
                )
                if matched is None:
                    scan_state.failure_envelope = _unverified_envelope(
                        coverage.ProjectionReasonCode.DIGEST_MISMATCH,
                        (owner_ctx.scope_key,),
                        kernel.ProofVerdict.CORRUPT,
                    )
                    return None
                if not matched:
                    continue
                after_sort_key = (
                    (after_key[2], after_key[3]) if (after_key is not None and prefix == after_key[:2]) else None
                )
                page_idx = 0
                if after_sort_key is not None:
                    while page_idx < len(meta.page_refs):
                        if layout.page_max_sort_key(meta.page_refs[page_idx]) > after_sort_key:
                            break
                        page_idx += 1
                    if page_idx >= len(meta.page_refs):
                        continue
                ref = meta.page_refs[page_idx]
                sort_key = layout.page_min_sort_key(ref)
                if after_sort_key is not None and sort_key <= after_sort_key:
                    ref_max = layout.page_max_sort_key(ref)
                    hint = page_hints.get(f"{owner_ctx.owner_key}/{bucket_name}")
                    if hint is not None and hint[0] == meta.revision:
                        hint_key = (hint[1], hint[2])
                        if after_sort_key < hint_key <= ref_max:
                            sort_key = hint_key
                    if sort_key <= after_sort_key:
                        sort_key = after_sort_key
                cursor = _BucketCursor(owner_ctx, owner_idx, bucket_name, meta, page_idx)
                heapq.heappush(
                    heap, (prefix[0], prefix[1], sort_key[0], sort_key[1], _HEAP_PAGE, owner_idx, seq, cursor)
                )
                seq += 1
        return heap

    def _collect_page_hints(
        self,
        heap: Sequence[tuple[Any, ...]],
        last_key: kernel.SelectionKey | None,
        incoming_hints: Mapping[str, tuple[int, int, str]],
        pending_dep: _PendingDep | None = None,
    ) -> dict[str, tuple[int, int, str]]:
        if last_key is None:
            return {}
        after_sort_key = (last_key[2], last_key[3])
        hints: dict[str, tuple[int, int, str]] = {}
        for role_rank, band, qrank, tid, kind, _owner_idx, _seq, cursor in heap:
            if (role_rank, band) != last_key[:2]:
                continue
            bkey = f"{cursor.owner_ctx.owner_key}/{cursor.bucket_name}"
            ref = cursor.meta.page_refs[cursor.page_idx]
            ref_min = layout.page_min_sort_key(ref)
            ref_max = layout.page_max_sort_key(ref)
            if (
                pending_dep is not None
                and bkey == pending_dep.bucket_key
                and (role_rank, band) == pending_dep.task_key[:2]
            ):
                pending_key = (pending_dep.task_key[2], pending_dep.task_key[3])
                if after_sort_key < pending_key:
                    hints[bkey] = (cursor.meta.revision, pending_key[0], pending_key[1])
                continue
            if kind == _HEAP_ENTRY:
                if ref_min <= after_sort_key < (qrank, tid):
                    hints[bkey] = (cursor.meta.revision, qrank, tid)
            else:
                inc = incoming_hints.get(bkey)
                if inc is not None and inc[0] == cursor.meta.revision and after_sort_key < (inc[1], inc[2]) <= ref_max:
                    hints[bkey] = inc
        if pending_dep is not None and pending_dep.bucket_key not in hints and pending_dep.task_key[:2] == last_key[:2]:
            pending_key = (pending_dep.task_key[2], pending_dep.task_key[3])
            if after_sort_key < pending_key:
                hints[pending_dep.bucket_key] = (pending_dep.bucket_rev, pending_key[0], pending_key[1])
        return hints

    def _hydrate_live_task(
        self,
        entry: layout.BucketEntry,
        owner_ctx: _OwnerContext,
        machine: kernel.MachineName,
        scan_state: _ScanState,
        *,
        entry_expedited: bool = False,
    ) -> tuple[project.TaskAggregate | None, bool]:
        task = self._reader.read_task(entry.task_id, ensure_durable=False)
        if task is None:
            if self._reader.read_task_tombstone(entry.task_id, ensure_durable=False):
                return None, True
            scan_state.failure_envelope = _unverified_envelope(_INDEX_UNAVAILABLE, (owner_ctx.scope_key,))
            return None, False
        bad_gather = task.scheduling.gather is not None and task.scheduling.gather.target_machine != machine
        bad_placement = task.placement.mode is kernel.PlacementMode.MACHINES and machine not in task.placement.machines
        if (
            _inspect.task_control_ineligible(task)
            or (task.scheduling.ready_generation, task.scheduling.queue_rank, task.scheduling.expedited)
            != (entry.ready_generation, entry.queue_rank, entry_expedited)
            or bad_gather
            or bad_placement
        ):
            return None, True
        if task.group_name is not None:
            group = owner_ctx.group
            worker = owner_ctx.worker_entry
            cancelled_by_barrier = bool(
                group
                and task.group_seq
                and any(b.state == "active" and task.group_seq <= b.high_watermark for b in group.cancellation_barriers)
            )
            if (
                not group
                or not worker
                or group.name != task.group_name
                or group.dispatch_state != "active"
                or worker.state != "active"
                or cancelled_by_barrier
            ):
                return None, True
        return task, True

    def _build_candidate(
        self,
        task: project.TaskAggregate,
        owner_ctx: _OwnerContext,
        lane: LaneLiteral,
    ) -> kernel.Candidate:
        spec = task.spec_ref
        group = owner_ctx.group
        worker = owner_ctx.worker_entry
        requested_gpus = spec.requested_gpus if lane == "gpu" else 0
        requested_cpus = 0 if lane == "gpu" else (spec.requested_cpus or 0)
        return kernel.Candidate(
            task_id=task.task_id,
            task_revision=task.rev or kernel.Revision(1),
            ready_generation=kernel.Generation(task.scheduling.ready_generation),
            lane=kernel.Lane(lane),
            admission_role=owner_ctx.admission_role,
            requested_gpus=requested_gpus,
            requested_cpus=requested_cpus,
            group_name=task.group_name,
            group_dispatch_epoch=kernel.Epoch(group.dispatch_epoch) if group else None,
            group_worker_set_epoch=kernel.Epoch(group.worker_set_epoch) if group else None,
            worker_state_epoch=kernel.Epoch(worker.state_epoch) if worker else None,
            worker_scheduling_role=owner_ctx.admission_role if worker else None,
            gpu_limit_gpus=worker.gpu_limit_gpus if worker else None,
            queue_rank=task.scheduling.queue_rank,
            priority_band=layout.bucket_priority_band(
                _owner_group_priority(owner_ctx), expedited=task.scheduling.expedited
            ),
        )

    def _check_gather_admission(
        self,
        task: project.TaskAggregate,
        lane: LaneLiteral,
        machine_view: kernel.MachineView,
        gather_decision: kernel.GatherPolicyDecision | None,
    ) -> tuple[bool, bool]:
        if lane == "cpu" or gather_decision is None:
            return True, False
        if gather_decision.target_task_id == task.task_id:
            return gather_decision.target_runnable, not gather_decision.target_runnable
        same_group = task.group_name is not None and task.group_name == gather_decision.target_group_name
        decision = kernel.evaluate_gather_competitor_admission(
            gather_decision,
            competitor_gpus=task.spec_ref.requested_gpus,
            same_group=same_group,
            machine_view=machine_view,
            competitor_task_id=task.task_id,
        )
        return decision.allowed, not decision.allowed

    def _scan_one(
        self,
        machine_view: kernel.MachineView,
        lanes: frozenset[str],
        usage: Mapping[kernel.GroupName, int],
        continuation: Mapping[str, Any] | None,
        options: _ScanOptions,
    ) -> _ScanOutcome | coverage.CoverageEnvelope:
        try:
            machine = machine_view.machine_name
            partial_envelope = coverage.CoverageEnvelope(
                coverage.CoverageState.PARTIAL,
                kernel.ProofVerdict.INCOMPLETE,
                reason=_BUDGET_EXHAUSTED.to_ref(),
            )
            if (
                machine_view.is_stale
                or not any(machine_view.is_lane_capacity_known(ln) for ln in lanes)
                or not machine_view.group_usage_known
            ):
                return _unverified_envelope(_INDEX_UNAVAILABLE)

            scan_state = _ScanState(
                waiting_task_ids=set(),
                pinned_prereq_entries={},
                observed_prereq_entries={},
                limit_blocked_group_usage={},
            )
            (
                after_key,
                page_hints,
                resume_pending_dep,
                resume_gather_pending_dep,
                carried_waiting_ids,
                carried_pinned_versions,
                resume_owner_offset,
                resume_owner_batch_end,
                resume_digest,
                resume_best_candidate,
                resume_min_agg,
                resume_min_exc,
                resume_limit_blocked,
                resume_gather_blocked,
            ) = _parse_continuation(continuation)
            if carried_pinned_versions:
                carried_scopes = tuple(sorted(carried_pinned_versions))
                if not self._capture_obs_prereq_scopes(carried_scopes, scan_state):
                    return scan_state.failure_envelope or _unverified_envelope(_INDEX_UNAVAILABLE, carried_scopes)
                stale_carried = tuple(
                    scope_key
                    for scope_key in carried_scopes
                    if (
                        scan_state.observed_prereq_entries[scope_key].incarnation,
                        scan_state.observed_prereq_entries[scope_key].rev,
                    )
                    != carried_pinned_versions[scope_key]
                )
                if stale_carried:
                    return _unverified_envelope(_VECTOR_CHANGED, stale_carried, kernel.ProofVerdict.STALE)

            catalog, failure = self._capture_ready_vector(())
            if failure is not None or catalog is None:
                return failure or _unverified_envelope(_INDEX_UNAVAILABLE)
            owner_scopes = _inspect.discover_owner_scopes(self._layout, machine=machine, reader=self._reader)
            gather_scope = kernel.ScopeKey(f"ready:gather.{machine.value}")
            extra_scopes = (gather_scope,) if self._layout.scope_dir(gather_scope).is_dir() else ()
            vector_before, capture_fail = self._capture_ready_vector(owner_scopes, extra_scopes)
            if capture_fail is not None or vector_before is None:
                return capture_fail or _unverified_envelope(_INDEX_UNAVAILABLE)
            if vector_before.catalog_entry != catalog.catalog_entry:
                return _unverified_envelope(_VECTOR_CHANGED, (_inspect._CATALOG_SCOPE_KEY,), kernel.ProofVerdict.STALE)
            digest = _scan_digest(vector_before, machine_view, lanes, usage, options)
            scan_state.owner_vector_digest = digest
            if resume_digest != digest:
                # Restart ranking. An unfinished prerequisite check is reusable only
                # after matching its task key, revision, prerequisites and observation pins.
                after_key = None
                page_hints = {}
                resume_owner_offset = 0
                resume_owner_batch_end = None
            else:
                scan_state.pinned_prereq_entries.update(scan_state.observed_prereq_entries)
                scan_state.last_key = after_key
                scan_state.waiting_task_ids.update(carried_waiting_ids)
                scan_state.best_candidate = resume_best_candidate
                scan_state.min_aggregation_needed = resume_min_agg
                scan_state.min_exceeded_visible_needed = resume_min_exc
                scan_state.limit_blocked_group_usage.update(resume_limit_blocked)
                scan_state.gather_blocked = resume_gather_blocked

            def _gather_dep_hook(target: project.TaskAggregate) -> tuple[bool, bool]:
                gather_state = _ScanState(
                    waiting_task_ids=set(),
                    pinned_prereq_entries={},
                    observed_prereq_entries=scan_state.observed_prereq_entries,
                    limit_blocked_group_usage={},
                )
                target_band = layout.bucket_priority_band(
                    kernel.GroupPriority.NORMAL, expedited=target.scheduling.expedited
                )
                target_key = (0, target_band, target.scheduling.queue_rank, target.task_id.value)
                target_rev = 0 if target.rev is None else target.rev.value
                live_prereqs = _inspect.read_task_prereqs(target, self._reader)
                gather_max_hydrations = (
                    options.max_task_hydrations
                    if options.max_task_hydrations is not None
                    else (options.budget.policy.items_limit if options.budget is not None else None)
                )
                gp = resume_gather_pending_dep
                if (
                    gp is not None
                    and gp.task_id == target.task_id.value
                    and gp.task_rev == target_rev
                    and gp.ready_generation == target.scheduling.ready_generation
                    and gp.prereq_count == len(live_prereqs)
                    and gp.prereqs_digest == _prereqs_digest(live_prereqs)
                    and live_prereqs
                ):
                    dep_gate, prereq_scopes = self._hydrate_prereqs(
                        target_key,
                        gp.bucket_key,
                        gp.bucket_rev,
                        gp.task_id,
                        gp.task_rev,
                        gp.ready_generation,
                        live_prereqs,
                        gather_state,
                        gather_max_hydrations,
                        prior_next_index=gp.next_index,
                        prior_gate_state=kernel.DependencyGateState(gp.gate_state),
                        prior_obs_versions_digest=gp.obs_versions_digest,
                        budget=options.budget,
                        consume_item=False,
                    )
                else:
                    dep_gate, prereq_scopes = self._hydrate_prereqs(
                        target_key,
                        f"gather.{machine.value}",
                        0,
                        target.task_id.value,
                        target_rev,
                        target.scheduling.ready_generation,
                        live_prereqs,
                        gather_state,
                        gather_max_hydrations,
                        budget=options.budget,
                        consume_item=False,
                    )
                if gather_state.failure_envelope is not None:
                    scan_state.failure_envelope = gather_state.failure_envelope
                    return False, False
                if gather_state.budget_hit:
                    scan_state.gather_pending_dep = gather_state.pending_dep
                    scan_state.pending_dep = resume_pending_dep
                    scan_state.budget_hit = True
                    return False, False
                scan_state.gather_pending_dep = None
                if dep_gate is kernel.DependencyGateState.WAITING:
                    scan_state.note_waiting(target.task_id, prereq_scopes)
                elif prereq_scopes:
                    scan_state.note_checked_prereqs(prereq_scopes)
                is_known = dep_gate not in {None, kernel.DependencyGateState.WAITING}
                is_infeasible = dep_gate in {kernel.DependencyGateState.BLOCKED, kernel.DependencyGateState.INVALID}
                return is_known, is_infeasible

            slot = self._reader.read_gather_slot(machine, ensure_durable=False)
            gather_decision = None
            if slot is not None and slot.phase != "IDLE":
                # Pre-admit and consume the Gather target hydration budget BEFORE eval_gather_slot reads
                # the target (so infeasible targets are metered too, and nested prereq checks never double-claim).
                admitted_g, g_res = _admit_hydration_budget(options.budget, scan_state)
                if not admitted_g:
                    scan_state.pending_dep = resume_pending_dep
                    scan_state.gather_pending_dep = resume_gather_pending_dep
                    if resume_owner_offset > 0 or resume_owner_batch_end is not None:
                        scan_state.owner_offset = resume_owner_offset
                        scan_state.owner_batch_end = resume_owner_batch_end
                    scan_state.budget_hit = True
                    scan_state.page_hints = dict(page_hints)
                    return _ScanOutcome(
                        candidate=None,
                        demand_task_id=None,
                        gather_decision=None,
                        coverage_proof=None,
                        coverage_envelope=partial_envelope,
                        scan_state=scan_state,
                        gather_blocked=False,
                    )
                # Gather prelude charges 1 read op without consuming bucket-scan items so 1-item
                # WorkBudget slices can still advance Ready bucket progress after Gather evaluation.
                _finish_hydration_budget(options.budget, g_res, consume_item=False)
            gather_decision = _inspect.eval_gather_slot(
                slot,
                machine,
                machine_view,
                usage,
                self._reader,
                _gather_dep_hook,
            )
            if scan_state.budget_hit and scan_state.failure_envelope is None:
                if resume_owner_offset > 0 or resume_owner_batch_end is not None:
                    scan_state.owner_offset = resume_owner_offset
                    scan_state.owner_batch_end = resume_owner_batch_end
                scan_state.page_hints = dict(page_hints)
                return _ScanOutcome(
                    candidate=None,
                    demand_task_id=None,
                    gather_decision=gather_decision,
                    coverage_proof=None,
                    coverage_envelope=partial_envelope,
                    scan_state=scan_state,
                    gather_blocked=False,
                )
            vector_map = {entry.scope_key: entry for entry in vector_before.all_entries()}
            load_budget_exhausted = False
            resuming_mid_batch = resume_owner_batch_end is not None and (
                after_key is not None or resume_pending_dep is not None
            )
            effective_batch_cap = resume_owner_batch_end if resuming_mid_batch else None
            if scan_state.failure_envelope is not None:
                owners, load_err, batch_end_idx = [], scan_state.failure_envelope, resume_owner_offset
            else:
                owners, load_err, batch_end_idx = self._load_owners_resumable(
                    owner_scopes,
                    machine,
                    options.allow_borrow,
                    vector_map,
                    budget=options.budget,
                    start_index=resume_owner_offset,
                    end_index=effective_batch_cap,
                    reserve_ops=4,
                )
            if (
                scan_state.failure_envelope is None
                and load_err is not None
                and load_err.reason is not None
                and load_err.reason.code == _BUDGET_EXHAUSTED.value
            ):
                load_budget_exhausted = True
                if not owners:
                    scan_state.pending_dep = resume_pending_dep
                    scan_state.gather_pending_dep = resume_gather_pending_dep
                    if batch_end_idx > resume_owner_offset:
                        scan_state.owner_offset = batch_end_idx
                        scan_state.owner_batch_end = None
                    elif resume_owner_offset > 0:
                        scan_state.owner_offset = resume_owner_offset
                        scan_state.owner_batch_end = resume_owner_batch_end
                    scan_state.budget_hit = True
                    scan_state.page_hints = dict(page_hints)
                    return _ScanOutcome(
                        candidate=None,
                        demand_task_id=None,
                        gather_decision=gather_decision,
                        coverage_proof=None,
                        coverage_envelope=partial_envelope,
                        scan_state=scan_state,
                        gather_blocked=scan_state.gather_blocked,
                    )
                load_err = None
            if scan_state.failure_envelope is not None or load_err is not None:
                return _ScanOutcome(
                    candidate=None,
                    demand_task_id=None,
                    gather_decision=gather_decision,
                    coverage_proof=None,
                    coverage_envelope=scan_state.failure_envelope or load_err,  # type: ignore[arg-type]
                    scan_state=scan_state,
                    gather_blocked=False,
                )

            heap = self._build_merge_heap(owners, machine, lanes, scan_state, after_key, page_hints)
            if heap is None:
                return _ScanOutcome(
                    candidate=None,
                    demand_task_id=None,
                    gather_decision=gather_decision,
                    coverage_proof=None,
                    coverage_envelope=scan_state.failure_envelope or partial_envelope,
                    scan_state=scan_state,
                    gather_blocked=False,
                )

            visible_gpu_count = kernel.compute_usable_gpus(machine_view)[0]
            seq = len(heap)
            selected_candidate: kernel.Candidate | None = None
            selected_candidate_scope: str | None = None
            demand_task_id: kernel.TaskId | None = None
            gather_blocked_any = scan_state.gather_blocked

            while heap:
                if options.max_task_hydrations is not None and scan_state.hydrations >= options.max_task_hydrations:
                    scan_state.budget_hit = True
                    break
                top_kind = heap[0][4]
                if top_kind == _HEAP_PAGE:
                    if options.max_page_reads is not None and scan_state.page_reads >= options.max_page_reads:
                        scan_state.pending_dep = resume_pending_dep
                        scan_state.budget_hit = True
                        break
                    page_res = None
                    if options.budget is not None:
                        page_res = options.budget.reserve(max_operations=1)
                        if page_res is None:
                            scan_state.pending_dep = resume_pending_dep
                            scan_state.budget_hit = True
                            break
                    role_rank, band, _qk, _tk, _kind, owner_idx, _seq, cursor = heapq.heappop(heap)
                    scan_state.page_reads += 1
                    try:
                        raw_entries = self._read_bucket_page(cursor.owner_ctx, cursor.meta.page_refs[cursor.page_idx])
                    finally:
                        if page_res is not None:
                            page_res.commit(actual_operations=1)
                    after_sort_key = (
                        (after_key[2], after_key[3])
                        if (after_key is not None and (role_rank, band) == after_key[:2])
                        else None
                    )
                    filtered = (
                        tuple(item for item in raw_entries if item.sort_key > after_sort_key)
                        if after_sort_key is not None
                        else raw_entries
                    )
                    if filtered:
                        first = filtered[0]
                        next_cursor = _BucketCursor(
                            cursor.owner_ctx,
                            owner_idx,
                            cursor.bucket_name,
                            cursor.meta,
                            cursor.page_idx,
                            filtered,
                            0,
                        )
                        heapq.heappush(
                            heap,
                            (
                                role_rank,
                                band,
                                first.queue_rank,
                                first.task_id.value,
                                _HEAP_ENTRY,
                                owner_idx,
                                seq,
                                next_cursor,
                            ),
                        )
                        seq += 1
                    elif cursor.page_idx + 1 < len(cursor.meta.page_refs):
                        next_idx = cursor.page_idx + 1
                        nq, nt = layout.page_min_sort_key(cursor.meta.page_refs[next_idx])
                        next_cursor = _BucketCursor(
                            cursor.owner_ctx, owner_idx, cursor.bucket_name, cursor.meta, next_idx
                        )
                        heapq.heappush(
                            heap,
                            (
                                role_rank,
                                band,
                                nq,
                                nt,
                                _HEAP_PAGE,
                                owner_idx,
                                seq,
                                next_cursor,
                            ),
                        )
                        seq += 1
                    continue

                role_rank, band, queue_rank, task_str, _kind, owner_idx, _seq, cursor = heapq.heappop(heap)
                assert cursor.entries is not None
                entry = cursor.entries[cursor.entry_idx]
                owner_ctx = cursor.owner_ctx
                current_key = (role_rank, band, queue_rank, task_str)
                # Enqueue the next in-memory entry (0 I/O) or next unloaded page descriptor (0 I/O) immediately.
                if cursor.entry_idx + 1 < len(cursor.entries):
                    next_eidx = cursor.entry_idx + 1
                    next_entry = cursor.entries[next_eidx]
                    next_cursor = _BucketCursor(
                        owner_ctx,
                        owner_idx,
                        cursor.bucket_name,
                        cursor.meta,
                        cursor.page_idx,
                        cursor.entries,
                        next_eidx,
                    )
                    heapq.heappush(
                        heap,
                        (
                            role_rank,
                            band,
                            next_entry.queue_rank,
                            next_entry.task_id.value,
                            _HEAP_ENTRY,
                            owner_idx,
                            seq,
                            next_cursor,
                        ),
                    )
                    seq += 1
                elif cursor.page_idx + 1 < len(cursor.meta.page_refs):
                    next_pidx = cursor.page_idx + 1
                    nq, nt = layout.page_min_sort_key(cursor.meta.page_refs[next_pidx])
                    next_cursor = _BucketCursor(owner_ctx, owner_idx, cursor.bucket_name, cursor.meta, next_pidx)
                    heapq.heappush(
                        heap,
                        (
                            role_rank,
                            band,
                            nq,
                            nt,
                            _HEAP_PAGE,
                            owner_idx,
                            seq,
                            next_cursor,
                        ),
                    )
                    seq += 1

                if resume_pending_dep is not None and resume_pending_dep.task_key != current_key:
                    resume_pending_dep = None

                bucket_key = f"{owner_ctx.owner_key}/{cursor.bucket_name}"
                bucket_rev = cursor.meta.revision
                task: project.TaskAggregate | None
                dep_gate: kernel.DependencyGateState | None
                prereq_scopes: tuple[kernel.ScopeKey, ...]
                if resume_pending_dep is not None:
                    active_pd = resume_pending_dep
                    resume_pending_dep = None
                    # Charge the live-task read against max_task_hydrations except when budget <= 1,
                    # where a single bounded continuation revalidation preserves forward progress.
                    charged_resume_read = options.max_task_hydrations is None or options.max_task_hydrations > 1
                    admitted, task_res = _admit_hydration_budget(options.budget, scan_state)
                    if not admitted:
                        scan_state.pending_dep = active_pd
                        break
                    if charged_resume_read:
                        scan_state.hydrations += 1
                    try:
                        task, live_ok = self._hydrate_live_task(
                            entry,
                            owner_ctx,
                            machine,
                            scan_state,
                            entry_expedited=cursor.meta.address.expedited,
                        )
                    finally:
                        # Target revalidation on continuation resume charges 1 read op without consuming
                        # an item so 1-item WorkBudget slices can advance pending_dep.next_index.
                        _finish_hydration_budget(options.budget, task_res, consume_item=False)
                    if not live_ok:
                        return _ScanOutcome(
                            candidate=None,
                            demand_task_id=None,
                            gather_decision=gather_decision,
                            coverage_proof=None,
                            coverage_envelope=scan_state.failure_envelope or _unverified_envelope(_INDEX_UNAVAILABLE),
                            scan_state=scan_state,
                            gather_blocked=gather_blocked_any,
                        )
                    if task is None:
                        if not charged_resume_read:
                            scan_state.hydrations += 1
                        scan_state.last_key = current_key
                        continue
                    live_rev = 0 if task.rev is None else task.rev.value
                    live_prereqs = _inspect.read_task_prereqs(task, self._reader)
                    if (
                        live_rev == active_pd.task_rev
                        and task.scheduling.ready_generation == active_pd.ready_generation
                        and len(live_prereqs) == active_pd.prereq_count
                        and _prereqs_digest(live_prereqs) == active_pd.prereqs_digest
                    ):
                        dep_gate, prereq_scopes = self._hydrate_prereqs(
                            current_key,
                            bucket_key,
                            bucket_rev,
                            active_pd.task_id,
                            active_pd.task_rev,
                            active_pd.ready_generation,
                            live_prereqs,
                            scan_state,
                            options.max_task_hydrations,
                            prior_next_index=active_pd.next_index,
                            prior_gate_state=kernel.DependencyGateState(active_pd.gate_state),
                            prior_obs_versions_digest=active_pd.obs_versions_digest,
                            budget=options.budget,
                        )
                    else:
                        if not charged_resume_read:
                            scan_state.hydrations += 1
                        dep_gate, prereq_scopes = self._evaluate_dependencies(
                            task,
                            scan_state,
                            options.max_task_hydrations,
                            task_key=current_key,
                            bucket_key=bucket_key,
                            bucket_rev=bucket_rev,
                            budget=options.budget,
                        )
                    if scan_state.budget_hit or scan_state.failure_envelope is not None:
                        break
                else:
                    admitted, task_res = _admit_hydration_budget(options.budget, scan_state)
                    if not admitted:
                        break
                    scan_state.hydrations += 1
                    try:
                        task, live_ok = self._hydrate_live_task(
                            entry,
                            owner_ctx,
                            machine,
                            scan_state,
                            entry_expedited=cursor.meta.address.expedited,
                        )
                    finally:
                        _finish_hydration_budget(options.budget, task_res)
                    if not live_ok:
                        return _ScanOutcome(
                            candidate=None,
                            demand_task_id=None,
                            gather_decision=gather_decision,
                            coverage_proof=None,
                            coverage_envelope=scan_state.failure_envelope or _unverified_envelope(_INDEX_UNAVAILABLE),
                            scan_state=scan_state,
                            gather_blocked=gather_blocked_any,
                        )
                    if task is None:
                        scan_state.last_key = current_key
                        continue
                    dep_gate, prereq_scopes = self._evaluate_dependencies(
                        task,
                        scan_state,
                        options.max_task_hydrations,
                        task_key=current_key,
                        bucket_key=bucket_key,
                        bucket_rev=bucket_rev,
                        budget=options.budget,
                    )
                    if scan_state.budget_hit or scan_state.failure_envelope is not None:
                        break

                scan_state.last_key = current_key
                if dep_gate is kernel.DependencyGateState.WAITING:
                    scan_state.note_waiting(task.task_id, prereq_scopes)
                    continue
                if dep_gate in {kernel.DependencyGateState.BLOCKED, kernel.DependencyGateState.INVALID}:
                    continue
                scan_state.note_checked_prereqs(prereq_scopes)

                lane, width = _inspect.task_lane_width(task)
                if not machine_view.is_lane_capacity_known(lane):
                    continue
                gpu_limit = None if owner_ctx.worker_entry is None else owner_ctx.worker_entry.gpu_limit_gpus
                group_used = usage.get(task.group_name, 0) if task.group_name else 0
                fits_capacity = (
                    width <= options.free_gpu_capacity if lane == "gpu" else width <= options.free_cpu_capacity
                )
                fits_limit = lane == "cpu" or kernel.fits_worker_gpu_limit(width, gpu_limit, used=group_used)
                gather_ok, gather_blocked = self._check_gather_admission(task, lane, machine_view, gather_decision)
                gather_blocked_any = gather_blocked_any or gather_blocked

                if owner_ctx.admission_role is kernel.AdmissionRole.PRIMARY:
                    if lane == "gpu" and (
                        width > visible_gpu_count or not kernel.fits_worker_gpu_limit(width, gpu_limit)
                    ):
                        scan_state.min_exceeded_visible_needed = (
                            width
                            if scan_state.min_exceeded_visible_needed is None
                            else min(scan_state.min_exceeded_visible_needed, width)
                        )
                        continue
                    if lane == "gpu" and not fits_limit and task.group_name is not None:
                        scan_state.limit_blocked_group_usage[task.group_name.value] = group_used
                    elif lane == "gpu" and not fits_capacity:
                        scan_state.min_aggregation_needed = (
                            width
                            if scan_state.min_aggregation_needed is None
                            else min(scan_state.min_aggregation_needed, width)
                        )
                    if options.stop_on_primary_demand and fits_capacity and fits_limit and gather_ok:
                        demand_task_id = task.task_id
                        break

                if fits_capacity and fits_limit and gather_ok and selected_candidate is None:
                    selected_candidate = self._build_candidate(task, owner_ctx, lane)
                    selected_candidate_scope = owner_ctx.scope_key.value
                    if options.stop_on_runnable:
                        break

            if selected_candidate is not None and selected_candidate_scope is not None:
                cur_key = kernel.candidate_sort_key(selected_candidate)
                if scan_state.best_candidate is None or cur_key < scan_state.best_candidate[:4]:
                    scan_state.best_candidate = (*cur_key, selected_candidate_scope)
            scan_state.gather_blocked = gather_blocked_any

            if scan_state.failure_envelope is not None or scan_state.budget_hit:
                if scan_state.budget_hit:
                    if resume_owner_offset > 0 or load_budget_exhausted or resuming_mid_batch:
                        scan_state.owner_offset = resume_owner_offset
                        scan_state.owner_batch_end = batch_end_idx
                    scan_state.page_hints = self._collect_page_hints(
                        heap,
                        scan_state.last_key,
                        page_hints,
                        scan_state.pending_dep,
                    )
                return _ScanOutcome(
                    candidate=selected_candidate,
                    demand_task_id=demand_task_id,
                    gather_decision=gather_decision,
                    coverage_proof=None,
                    coverage_envelope=scan_state.failure_envelope or partial_envelope,
                    scan_state=scan_state,
                    gather_blocked=gather_blocked_any,
                )

            if batch_end_idx < len(owner_scopes) and not (
                options.stop_on_primary_demand and demand_task_id is not None
            ):
                scan_state.owner_offset = batch_end_idx
                scan_state.owner_batch_end = None
                scan_state.last_key = None
                scan_state.pending_dep = None
                scan_state.gather_pending_dep = None
                scan_state.page_hints = None
                scan_state.budget_hit = True
                return _ScanOutcome(
                    candidate=None,
                    demand_task_id=None,
                    gather_decision=gather_decision,
                    coverage_proof=None,
                    coverage_envelope=partial_envelope,
                    scan_state=scan_state,
                    gather_blocked=gather_blocked_any,
                )

            if scan_state.best_candidate is not None and not (
                options.stop_on_primary_demand and demand_task_id is not None
            ):
                best_role_rank, _best_band, _best_qrank, best_tid_str, best_scope_str = scan_state.best_candidate
                cur_wins = False
                if selected_candidate is not None:
                    cur_key = kernel.candidate_sort_key(selected_candidate)
                    cur_wins = cur_key <= scan_state.best_candidate[:4]
                if not cur_wins:
                    admitted_b, b_res = _admit_hydration_budget(options.budget, scan_state)
                    if not admitted_b:
                        scan_state.owner_offset = len(owner_scopes)
                        scan_state.owner_batch_end = None
                        scan_state.budget_hit = True
                        return _ScanOutcome(
                            candidate=None,
                            demand_task_id=None,
                            gather_decision=gather_decision,
                            coverage_proof=None,
                            coverage_envelope=partial_envelope,
                            scan_state=scan_state,
                            gather_blocked=gather_blocked_any,
                        )
                    try:
                        best_task = self._reader.read_task(kernel.TaskId(best_tid_str), ensure_durable=False)
                    finally:
                        _finish_hydration_budget(options.budget, b_res)
                    best_owner_key = layout.owner_key_from_scope_key(kernel.ScopeKey(best_scope_str))
                    best_group = (
                        self._reader.read_group(kernel.GroupName(best_owner_key[6:]), ensure_durable=False)
                        if best_owner_key.startswith("group.")
                        else None
                    )
                    best_worker = None if best_group is None else best_group.worker_set.get(machine.value)
                    group_ok = (not best_owner_key.startswith("group.")) or (
                        best_group is not None
                        and best_group.dispatch_state == "active"
                        and best_worker is not None
                        and best_worker.state == "active"
                    )
                    if best_task is None or best_task.phase != "queued" or best_task.scheduling.paused or not group_ok:
                        return _ScanOutcome(
                            candidate=None,
                            demand_task_id=None,
                            gather_decision=gather_decision,
                            coverage_proof=None,
                            coverage_envelope=_unverified_envelope(
                                _VECTOR_CHANGED, (kernel.ScopeKey(best_scope_str),), kernel.ProofVerdict.STALE
                            ),
                            scan_state=scan_state,
                            gather_blocked=gather_blocked_any,
                        )
                    best_ctx = _OwnerContext(
                        scope_key=kernel.ScopeKey(best_scope_str),
                        owner_key=best_owner_key,
                        admission_role=(
                            kernel.AdmissionRole.PRIMARY if best_role_rank == 0 else kernel.AdmissionRole.BORROW
                        ),
                        role_rank=best_role_rank,
                        group=best_group,
                        worker_entry=best_worker,
                        manifest=None,
                    )
                    best_lane, _best_width = _inspect.task_lane_width(best_task)
                    selected_candidate = self._build_candidate(best_task, best_ctx, best_lane)

            proof, envelope = self._finalize_ready_proof(vector_before, scan_state)
            if proof is None:
                selected_candidate = None
                demand_task_id = None
            return _ScanOutcome(
                candidate=selected_candidate,
                demand_task_id=demand_task_id,
                gather_decision=gather_decision,
                coverage_proof=proof,
                coverage_envelope=envelope,
                scan_state=scan_state,
                gather_blocked=gather_blocked_any,
            )
        except _PASSTHROUGH_ERRORS:
            raise
        except _READ_ERRORS as exc:
            return _inspect.err_env(exc)

    def select_next(
        self,
        selection_ctx: kernel.SelectionContext,
        machine_view: kernel.MachineView,
        continuation: Mapping[str, Any] | None = None,
        *,
        max_task_hydrations: int | None = None,
        max_page_reads: int | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> SelectionResult:
        """Select the first fitting runnable task via First-Fit k-way merge and Primary-Before-Borrow."""
        if type(selection_ctx) is not kernel.SelectionContext or type(machine_view) is not kernel.MachineView:
            raise kernel.ValidationError("invalid_selection_args", "Expected SelectionContext and MachineView.")
        lane = selection_ctx.lane.value
        unavailable_ref = _INDEX_UNAVAILABLE.to_ref()
        if machine_view.is_stale or not machine_view.is_lane_capacity_known(lane) or not machine_view.group_usage_known:
            return SelectionResult(
                outcome=kernel.Unresolved(unavailable_ref),
                coverage=_unverified_envelope(_INDEX_UNAVAILABLE),
            )
        free_gpus, free_cpus = _lane_capacities(machine_view, lane, selection_ctx.free_capacity)
        if (free_gpus if lane == "gpu" else free_cpus) == 0:
            return SelectionResult(
                outcome=kernel.NoFreeCapacity(),
                coverage=coverage.CoverageEnvelope(coverage.CoverageState.VERIFIED, kernel.ProofVerdict.VERIFIED),
            )
        usage = {**machine_view.group_gpu_usage, **selection_ctx.group_gpu_usage}
        scan_options = _ScanOptions(
            free_gpu_capacity=free_gpus,
            free_cpu_capacity=free_cpus,
            max_task_hydrations=max_task_hydrations,
            max_page_reads=max_page_reads,
            allow_borrow=selection_ctx.admission_role is kernel.AdmissionRole.BORROW,
            stop_on_runnable=True,
            stop_on_primary_demand=False,
            budget=budget,
        )
        outcome = self._scan_one(machine_view, frozenset({lane}), usage, continuation, scan_options)
        if isinstance(outcome, coverage.CoverageEnvelope):
            return SelectionResult(outcome=kernel.Unresolved(outcome.reason or unavailable_ref), coverage=outcome)

        hint = (
            {"gather": outcome.gather_decision.maintenance_hint.qualified}
            if (outcome.gather_decision and outcome.gather_decision.maintenance_hint)
            else None
        )
        waiting = tuple(sorted(outcome.scan_state.waiting_task_ids))
        pinned = tuple(sorted(outcome.scan_state.pinned_prereq_entries))

        def _make_result(
            sel_outcome: kernel.SelectionOutcome,
            proof: coverage.CoverageProof | None = None,
        ) -> SelectionResult:
            return SelectionResult(
                outcome=sel_outcome,
                coverage_proof=proof,
                coverage=outcome.coverage_envelope,
                gather_decision=outcome.gather_decision,
                skipped_dependencies_waiting=waiting,
                pinned_prereq_scopes=pinned,
                maintenance_hint=hint,
            )

        next_cont = outcome.scan_state.continuation()
        if next_cont is not None:
            return _make_result(kernel.BudgetExhausted(next_cont))
        if outcome.candidate is not None:
            evidence = {
                "lane": lane,
                "role": outcome.candidate.admission_role.value,
                "queue_rank": outcome.candidate.queue_rank,
            }
            return _make_result(kernel.Selected(outcome.candidate, evidence), proof=outcome.coverage_proof)
        if outcome.coverage_proof and outcome.coverage_envelope.state is coverage.CoverageState.VERIFIED:
            return _make_result(kernel.Exhausted(), proof=outcome.coverage_proof)
        return _make_result(kernel.Unresolved(outcome.coverage_envelope.reason or unavailable_ref))

    def probe_primary_demand(
        self,
        machine_view: kernel.MachineView,
        free_capacity: int,
        lane: LaneLiteral,
        continuation: Mapping[str, Any] | None = None,
        *,
        max_task_hydrations: int | None = None,
        max_page_reads: int | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> PrimaryDemandResult:
        """Probe primary demand and mint ``PrimaryEmptinessWitness`` iff proof is clean and empty."""
        checked_lane = _validate_lane(lane)
        cap = kernel.require_strict_int(free_capacity, "free_capacity", min_value=0)
        if type(machine_view) is not kernel.MachineView:
            raise kernel.ValidationError("invalid_machine_view", "Expected MachineView.")
        machine = machine_view.machine_name
        unavailable_ref = _INDEX_UNAVAILABLE.to_ref()
        free_gpus, free_cpus = _lane_capacities(machine_view, checked_lane, cap)
        scan_options = _ScanOptions(
            free_gpu_capacity=free_gpus,
            free_cpu_capacity=free_cpus,
            max_task_hydrations=max_task_hydrations,
            max_page_reads=max_page_reads,
            allow_borrow=False,
            stop_on_runnable=False,
            stop_on_primary_demand=True,
            budget=budget,
        )
        outcome = self._scan_one(
            machine_view,
            frozenset({checked_lane}),
            machine_view.group_gpu_usage,
            continuation,
            scan_options,
        )
        if isinstance(outcome, coverage.CoverageEnvelope):
            return PrimaryDemandResult(
                state=kernel.PrimaryDemandState.UNRESOLVED,
                lane=checked_lane,
                machine_name=machine,
                coverage=outcome,
                reason=outcome.reason,
            )

        waiting = tuple(sorted(outcome.scan_state.waiting_task_ids))
        pinned = tuple(sorted(outcome.scan_state.pinned_prereq_entries))

        def _make_demand(
            state: kernel.PrimaryDemandState,
            *,
            witness: PrimaryEmptinessWitness | None = None,
            proof: coverage.CoverageProof | None = None,
            blocking_task_id: kernel.TaskId | None = None,
            next_continuation: Mapping[str, object] | None = None,
            reason: kernel.ReasonRef | None = None,
        ) -> PrimaryDemandResult:
            return PrimaryDemandResult(
                state=state,
                lane=checked_lane,
                machine_name=machine,
                witness=witness,
                coverage_proof=proof,
                coverage=outcome.coverage_envelope,
                blocking_task_id=blocking_task_id,
                gather_decision=outcome.gather_decision,
                skipped_dependencies_waiting=waiting,
                pinned_prereq_scopes=pinned,
                next_continuation=next_continuation,
                reason=reason,
            )

        next_cont = outcome.scan_state.continuation()
        if next_cont is not None:
            return _make_demand(
                kernel.PrimaryDemandState.UNRESOLVED,
                next_continuation=next_cont,
                reason=unavailable_ref,
            )
        if outcome.demand_task_id is not None:
            return _make_demand(
                kernel.PrimaryDemandState.PRIMARY_DEMAND,
                proof=outcome.coverage_proof,
                blocking_task_id=outcome.demand_task_id,
            )
        if (
            checked_lane == "gpu"
            and outcome.gather_decision
            and outcome.gather_decision.primary_demand is not kernel.PrimaryDemandState.NO_PRIMARY_DEMAND
        ):
            is_demand = outcome.gather_decision.primary_demand is kernel.PrimaryDemandState.PRIMARY_DEMAND
            blocking_task = outcome.gather_decision.target_task_id if is_demand else None
            return _make_demand(
                outcome.gather_decision.primary_demand,
                proof=outcome.coverage_proof if blocking_task else None,
                blocking_task_id=blocking_task,
                reason=outcome.gather_decision.reason,
            )
        if outcome.coverage_proof is None or outcome.coverage_envelope.state is not coverage.CoverageState.VERIFIED:
            return _make_demand(
                kernel.PrimaryDemandState.UNRESOLVED,
                reason=outcome.coverage_envelope.reason or unavailable_ref,
            )

        min_agg = outcome.scan_state.min_aggregation_needed
        min_exc = outcome.scan_state.min_exceeded_visible_needed
        limit_blocked = outcome.scan_state.limit_blocked_group_usage
        witness_digest = compute_primary_emptiness_witness_digest(
            lane=checked_lane,
            machine_name=machine,
            coverage_proof=outcome.coverage_proof,
            min_aggregation_needed=min_agg,
            min_exceeded_visible_needed=min_exc,
            limit_blocked_group_usage=limit_blocked,
        )
        witness = PrimaryEmptinessWitness(
            lane=checked_lane,
            machine_name=machine,
            coverage_proof=outcome.coverage_proof,
            min_aggregation_needed=min_agg,
            min_exceeded_visible_needed=min_exc,
            limit_blocked_group_usage=limit_blocked,
            witness_digest=witness_digest,
        )
        return _make_demand(
            kernel.PrimaryDemandState.NO_PRIMARY_DEMAND,
            witness=witness,
            proof=outcome.coverage_proof,
        )

    def probe_quiescence(
        self,
        machine_view: kernel.MachineView,
        mode: QuiescenceMode = "normal",
        continuation: Mapping[str, Any] | None = None,
        *,
        max_task_hydrations: int | None = None,
        max_page_reads: int | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> QuiescenceProbeResult:
        """Dual-lane quiescence scan; ``idle_job_probe`` separates Gather blocks from runnable work (G-13)."""
        if type(machine_view) is not kernel.MachineView or mode not in _QUIESCENCE_MODES:
            raise kernel.ValidationError("invalid_probe_args", f"Invalid MachineView or mode: {mode!r}.")
        unavailable_ref = _INDEX_UNAVAILABLE.to_ref()
        free_gpus = kernel.compute_usable_gpus(machine_view)[2] if machine_view.is_lane_capacity_known("gpu") else 0
        free_cpus = machine_view.unreserved_cpu_capacity if machine_view.is_lane_capacity_known("cpu") else 0
        scan_options = _ScanOptions(
            free_gpu_capacity=free_gpus,
            free_cpu_capacity=free_cpus,
            max_task_hydrations=max_task_hydrations,
            max_page_reads=max_page_reads,
            allow_borrow=True,
            stop_on_runnable=(mode == "normal"),
            stop_on_primary_demand=False,
            budget=budget,
        )
        outcome = self._scan_one(
            machine_view,
            frozenset({"gpu", "cpu"}),
            machine_view.group_gpu_usage,
            continuation,
            scan_options,
        )
        if isinstance(outcome, coverage.CoverageEnvelope):
            return QuiescenceProbeResult(
                mode=mode,
                state="unresolved",
                quiescent=False,
                has_runnable_candidate=False,
                has_primary_demand=False,
                gather_blocked=False,
                gather_infeasible=False,
                coverage=outcome,
                reason=outcome.reason,
            )

        gather_decision = outcome.gather_decision
        gather_infeasible = bool(
            gather_decision and gather_decision.state is kernel.GatherPolicyState.PERMANENTLY_INFEASIBLE
        )
        gather_unresolved = bool(gather_decision and gather_decision.state is kernel.GatherPolicyState.UNRESOLVED)
        gather_blocked = outcome.gather_blocked or bool(
            gather_decision and gather_decision.state in _GATHER_BLOCKING_STATES
        )
        has_primary_demand = bool(
            outcome.demand_task_id
            or (outcome.candidate is not None and outcome.candidate.admission_role is kernel.AdmissionRole.PRIMARY)
            or (gather_decision and gather_decision.primary_demand is kernel.PrimaryDemandState.PRIMARY_DEMAND)
        )
        has_runnable = bool(outcome.candidate or (gather_decision and gather_decision.target_runnable))
        waiting = tuple(sorted(outcome.scan_state.waiting_task_ids))
        pinned = tuple(sorted(outcome.scan_state.pinned_prereq_entries))

        def _make_quiescence(
            verdict: QuiescenceVerdict,
            is_quiescent: bool,
            *,
            proof: coverage.CoverageProof | None = None,
            blocking_lanes: tuple[LaneLiteral, ...] = (),
            next_continuation: Mapping[str, object] | None = None,
            reason: kernel.ReasonRef | None = None,
        ) -> QuiescenceProbeResult:
            return QuiescenceProbeResult(
                mode=mode,
                state=verdict,
                quiescent=is_quiescent,
                has_runnable_candidate=has_runnable,
                has_primary_demand=has_primary_demand,
                gather_blocked=gather_blocked,
                gather_infeasible=gather_infeasible,
                coverage_proof=proof,
                coverage=outcome.coverage_envelope,
                blocking_lanes=blocking_lanes,
                gather_decision=gather_decision,
                skipped_dependencies_waiting=waiting,
                pinned_prereq_scopes=pinned,
                next_continuation=next_continuation,
                reason=reason,
            )

        next_cont = outcome.scan_state.continuation()
        if next_cont is not None:
            return _make_quiescence("unresolved", False, next_continuation=next_cont, reason=unavailable_ref)
        if (
            outcome.coverage_proof is None
            or outcome.coverage_envelope.state is not coverage.CoverageState.VERIFIED
            or gather_unresolved
        ):
            reason = (
                gather_decision.reason if (gather_unresolved and gather_decision) else outcome.coverage_envelope.reason
            ) or unavailable_ref
            return _make_quiescence("unresolved", False, reason=reason)

        is_active = has_runnable if mode == "idle_job_probe" else (has_runnable or has_primary_demand)
        blocking_lanes: list[LaneLiteral] = []
        if is_active and outcome.candidate is not None:
            blocking_lanes.append("gpu" if outcome.candidate.lane is kernel.Lane.GPU else "cpu")
        if (
            is_active
            and gather_decision is not None
            and gather_decision.primary_demand is kernel.PrimaryDemandState.PRIMARY_DEMAND
            and "gpu" not in blocking_lanes
        ):
            blocking_lanes.append("gpu")
        return _make_quiescence(
            "active" if is_active else "quiescent",
            not is_active,
            proof=outcome.coverage_proof,
            blocking_lanes=tuple(blocking_lanes),
            reason=gather_decision.reason if gather_decision else None,
        )

    def verify_coverage(self, proof: coverage.CoverageProof) -> coverage.CoverageCheckResult:
        """Delegate live O(|scopes|) re-verification directly to ``CoverageVerifier``."""
        return self._get_verifier().verify_proof(proof)

    def compute_relative_position(
        self,
        task_id: kernel.TaskId | str,
        *,
        owner_scope_key: kernel.ScopeKey | None = None,
        bucket_name: str | None = None,
        max_page_reads: int = 256,
    ) -> int | str | None:
        """Delegate to ``ReadyIndex.compute_task_relative_position`` with coverage honesty."""
        tid = task_id if type(task_id) is kernel.TaskId else kernel.TaskId(task_id)
        try:
            task = self._reader.read_task(tid, ensure_durable=False)
            if task is None or task.phase != "queued" or task.scheduling.paused:
                return None
            scope_key = owner_scope_key or project.ready_owner_scope_key(task.placement, group_name=task.group_name)
            vector_before, capture_fail = self._capture_ready_vector((scope_key,))
            if capture_fail is not None or vector_before is None:
                return None
            if bucket_name is None:
                machines = None if task.placement.mode is kernel.PlacementMode.GROUP else task.placement.machines
                elig = layout.eligibility_key_for_machines(machines)[0]
                lane, width = _inspect.task_lane_width(task)
                addr = layout.PersistedBucketAddress(
                    layout.owner_key_from_scope_key(scope_key),
                    elig,
                    lane,
                    width,
                    expedited=task.scheduling.expedited,
                )
                bucket_name = layout.bucket_name_for_address(addr)
            position = self._ready_index.compute_task_relative_position(
                scope_key,
                bucket_name,
                tid,
                target_rank=task.scheduling.queue_rank,
                max_page_reads=max_page_reads,
            )
            if self._get_verifier().finalize_proof(vector_before).verdict is kernel.ProofVerdict.VERIFIED:
                return position
            return None
        except _PASSTHROUGH_ERRORS:
            raise
        except _READ_ERRORS:
            return None

    def inspect_queue(
        self,
        query: _inspect.QueueInspectQuery | None = None,
        *,
        machine_views: Mapping[str, kernel.MachineView] = MappingProxyType({}),
        budget: _inspect.QueueInspectBudget | None = None,
    ) -> _inspect.QueueSnapshot:
        """Delegate bounded zero-write queue inspection to ``inspect.build_queue_snapshot``."""
        return _inspect.build_queue_snapshot(
            self._ready_index,
            query,
            obs_query_store=self._obs_query_store,
            machine_views=machine_views,
            budget=budget,
            verifier=self._verifier,
            reader=self._reader,
        )


__all__ = (
    "LaneLiteral",
    "PrimaryDemandResult",
    "PrimaryEmptinessWitness",
    "QueueEngine",
    "QuiescenceMode",
    "QuiescenceProbeResult",
    "QuiescenceVerdict",
    "SelectionResult",
    "compute_primary_emptiness_witness_digest",
)
