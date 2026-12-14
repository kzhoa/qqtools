"""Lossless L0 wire adapter between runtime queue contracts and Project I/O records."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from ....runtime.queue_contracts import (
    BudgetExhausted,
    Candidate,
    Exhausted,
    NoFreeCapacity,
    RepairRequired,
    RepairScope,
    Selected,
    SelectionContext,
    SelectionOutcome,
    SelectionResult,
    SliceBudget,
    Unresolved,
)
from .fields import _require_exact_keys, _require_identifier, _require_nonnegative_int
from .records import (
    _OBSERVATION_REASONS,
    ProjectIORequest,
    ProjectIOResult,
    _freeze_json,
    _json_copy,
    _require_mapping,
    _require_record_size,
    _validate_candidate,
)

_EVIDENCE_KEYS = frozenset(
    {
        "scheduling_model",
        "outcome",
        "reason",
        "source_revisions",
        "candidate",
        "cursor",
        "continuation",
        "witness",
    }
)
_RANKED_CANDIDATE_EVIDENCE_KEYS = frozenset(
    {
        "scheduling_model",
        "kind",
        "queue_rank",
        "bucket_key",
        "bucket_revision",
        "gather_id",
        "gather_generation",
        "group_revision",
    }
)
_CANDIDATE_GROUP_OPTIONAL_FIELDS = (
    "group_dispatch_epoch",
    "group_worker_set_epoch",
    "worker_state_epoch",
    "worker_scheduling_role",
    "gpu_limit_gpus",
)


def freeze_mapping(value: Any) -> Any:
    """Recursively freeze mappings to MappingProxyType and sequences to tuples."""
    return _freeze_json(value)


def unfreeze_mapping(value: Any) -> Any:
    """Recursively copy frozen or mutable mappings/sequences to plain JSON containers."""
    return _json_copy(value)


def request_to_selection_context(
    request: ProjectIORequest,
    *,
    free_capacity: int | None = None,
    slice_budget: SliceBudget | None = None,
) -> SelectionContext:
    """Convert a validated ``scheduler_observe`` ProjectIORequest into SelectionContext."""
    if not isinstance(request, ProjectIORequest):
        raise ValueError("request must be a ProjectIORequest.")
    if request.operation_kind != "scheduler_observe":
        raise ValueError(f"Expected scheduler_observe request, got {request.operation_kind!r}.")

    params = request.parameters
    raw_free = free_capacity if free_capacity is not None else params.get("free_capacity")
    resolved_free = 4096 if raw_free is None else _require_nonnegative_int(raw_free, "free_capacity")

    raw_usage = params.get("group_gpu_usage")
    usage: dict[str, int] = {}
    if raw_usage is not None:
        usage_map = _require_mapping(raw_usage, "scheduler_observe.group_gpu_usage")
        for group_name, count in usage_map.items():
            validated_name = _require_identifier(group_name, "group_gpu_usage key")
            usage[validated_name] = _require_nonnegative_int(count, f"group_gpu_usage[{validated_name}]")

    budget = slice_budget if slice_budget is not None else SliceBudget()
    if not isinstance(budget, SliceBudget):
        raise ValueError("slice_budget must be a SliceBudget.")

    return SelectionContext(
        machine_name=params["machine_name"],
        lane=params["lane"],
        admission_role=params["admission_role"],
        binding_generation=request.registration_generation,
        free_capacity=resolved_free,
        group_gpu_usage=MappingProxyType(usage),
        slice_budget=budget,
    )


def request_continuation(request: ProjectIORequest) -> Mapping[str, Any] | None:
    """Extract and recursively freeze ``ranked_continuation`` from a scheduler_observe request."""
    if not isinstance(request, ProjectIORequest):
        raise ValueError("request must be a ProjectIORequest.")
    if request.operation_kind != "scheduler_observe":
        raise ValueError(f"Expected scheduler_observe request, got {request.operation_kind!r}.")
    raw_cont = request.parameters.get("ranked_continuation")
    if raw_cont is None:
        return None
    if not isinstance(raw_cont, Mapping):
        raise ValueError("scheduler_observe ranked_continuation must be an object or null.")
    return _freeze_json(raw_cont)


def _candidate_to_wire(candidate: Candidate, queue_evidence: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(candidate, Candidate):
        raise ValueError("Selected.candidate must be a Candidate.")
    if not isinstance(queue_evidence, Mapping):
        raise ValueError("Selected.queue_evidence must be a mapping.")
    unknown_keys = set(queue_evidence) - _RANKED_CANDIDATE_EVIDENCE_KEYS
    if unknown_keys:
        raise ValueError(f"Selected.queue_evidence has unknown fields: {sorted(unknown_keys)}.")

    attempt_id = (
        candidate.attempt_id
        if candidate.attempt_id is not None
        else f"{candidate.task_id}-attempt-{candidate.attempt_number}"
    )
    wire_candidate: dict[str, Any] = {
        "scheduling_model": queue_evidence.get("scheduling_model"),
        "kind": queue_evidence.get("kind"),
        "task_id": candidate.task_id,
        "task_revision": candidate.task_revision,
        "ready_generation": candidate.ready_generation,
        "queue_rank": queue_evidence.get("queue_rank"),
        "group_name": candidate.group_name,
        "admission_role": candidate.admission_role,
        "lane": candidate.lane,
        "requested_gpus": candidate.requested_gpus,
        "requested_cpus": candidate.requested_cpus,
        "attempt_number": candidate.attempt_number,
        "attempt_id": attempt_id,
        "fencing_token": candidate.fencing_token,
    }
    kind = wire_candidate["kind"]
    if kind == "ready_v3_bucket_entry":
        wire_candidate["bucket_key"] = queue_evidence.get("bucket_key")
        wire_candidate["bucket_revision"] = queue_evidence.get("bucket_revision")
    elif kind == "active_gather_target":
        wire_candidate["gather_id"] = queue_evidence.get("gather_id")
        wire_candidate["gather_generation"] = queue_evidence.get("gather_generation")

    if "group_revision" in queue_evidence:
        wire_candidate["group_revision"] = queue_evidence["group_revision"]
    for field in _CANDIDATE_GROUP_OPTIONAL_FIELDS:
        value = getattr(candidate, field)
        if value is not None or (field == "gpu_limit_gpus" and candidate.group_name is not None):
            wire_candidate[field] = value

    return _validate_candidate(wire_candidate)


def _wire_to_candidate(wire_candidate: Mapping[str, Any]) -> tuple[Candidate, Mapping[str, Any]]:
    validated = _validate_candidate(wire_candidate)
    candidate = Candidate(
        task_id=validated["task_id"],
        task_revision=validated["task_revision"],
        ready_generation=validated["ready_generation"],
        lane=validated["lane"],
        admission_role=validated["admission_role"],
        requested_gpus=validated["requested_gpus"],
        requested_cpus=validated["requested_cpus"],
        group_name=validated["group_name"],
        group_dispatch_epoch=validated.get("group_dispatch_epoch"),
        group_worker_set_epoch=validated.get("group_worker_set_epoch"),
        worker_state_epoch=validated.get("worker_state_epoch"),
        worker_scheduling_role=validated.get("worker_scheduling_role"),
        gpu_limit_gpus=validated.get("gpu_limit_gpus"),
        attempt_number=validated["attempt_number"],
        attempt_id=validated["attempt_id"],
        fencing_token=validated["fencing_token"],
    )
    queue_evidence: dict[str, Any] = {
        "scheduling_model": validated["scheduling_model"],
        "kind": validated["kind"],
        "queue_rank": validated["queue_rank"],
    }
    if validated["kind"] == "ready_v3_bucket_entry":
        queue_evidence["bucket_key"] = validated["bucket_key"]
        queue_evidence["bucket_revision"] = validated["bucket_revision"]
    else:
        queue_evidence["gather_id"] = validated["gather_id"]
        queue_evidence["gather_generation"] = validated["gather_generation"]
    if "group_revision" in validated:
        queue_evidence["group_revision"] = validated["group_revision"]
    return candidate, _freeze_json(queue_evidence)


def _normalize_source_revisions(
    source_revisions: Mapping[str, int] | None,
    witness: Mapping[str, Any] | None,
) -> dict[str, int]:
    if source_revisions is not None:
        revisions = dict(_require_mapping(source_revisions, "scheduler_observe source_revisions"))
        if not set(revisions).issubset({"ready_v3_index"}):
            raise ValueError("scheduler_observe source_revisions has unknown fields.")
        if "ready_v3_index" in revisions:
            revisions["ready_v3_index"] = _require_nonnegative_int(
                revisions["ready_v3_index"], "source_revisions.ready_v3_index"
            )
        return revisions
    if witness is not None and "index_revision" in witness and witness["index_revision"] is not None:
        return {"ready_v3_index": _require_nonnegative_int(witness["index_revision"], "witness.index_revision")}
    return {}


def selection_result_to_wire(
    result: SelectionResult,
    *,
    source_revisions: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Encode an in-process SelectionResult into a strict L0 ``scheduler_observe`` evidence dict."""
    if not isinstance(result, SelectionResult):
        raise ValueError("result must be a SelectionResult.")

    witness: dict[str, Any] | None = None
    if result.witness is not None:
        if not isinstance(result.witness, Mapping):
            raise ValueError("SelectionResult.witness must be a mapping or None.")
        witness = _json_copy(result.witness)

    if result.maintenance_hint is not None:
        if not isinstance(result.maintenance_hint, Mapping):
            raise ValueError("SelectionResult.maintenance_hint must be a mapping or None.")
        if result.maintenance_hint.get("compaction_needed") is True:
            if witness is None:
                witness = {}
            witness["compaction_needed"] = True

    outcome_obj = result.outcome
    wire_candidate: dict[str, Any] | None = None
    wire_continuation: dict[str, Any] | None = None

    if isinstance(outcome_obj, Selected):
        wire_outcome = "candidate"
        wire_reason = "candidate_ready"
        wire_candidate = _candidate_to_wire(outcome_obj.candidate, outcome_obj.queue_evidence)
    elif isinstance(outcome_obj, BudgetExhausted):
        if not isinstance(outcome_obj.next_continuation, Mapping):
            raise ValueError("BudgetExhausted.next_continuation must be a mapping.")
        wire_outcome = "none"
        wire_reason = "slice_exhausted"
        wire_continuation = _json_copy(outcome_obj.next_continuation)
    elif isinstance(outcome_obj, Exhausted):
        wire_outcome = "none"
        wire_reason = "no_candidate"
    elif isinstance(outcome_obj, NoFreeCapacity):
        wire_outcome = "none"
        wire_reason = "no_free_capacity"
    elif isinstance(outcome_obj, RepairRequired):
        wire_outcome = "none"
        if outcome_obj.scope == RepairScope.INDEX_REBUILD:
            wire_reason = "ready_index_inactive"
        elif outcome_obj.scope == RepairScope.DIRTY_RECOVERY:
            wire_reason = "ready_v3_dirty"
        else:
            raise ValueError(f"Unsupported L0 RepairScope: {outcome_obj.scope!r}.")
    elif isinstance(outcome_obj, Unresolved):
        if outcome_obj.reason != "candidate_unresolved":
            raise ValueError(f"Unsupported L0 Unresolved reason: {outcome_obj.reason!r}.")
        wire_outcome = "none"
        wire_reason = "candidate_unresolved"
    else:
        raise ValueError(f"Unsupported SelectionOutcome: {type(outcome_obj).__name__}.")

    evidence: dict[str, Any] = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": wire_outcome,
        "reason": wire_reason,
        "source_revisions": _normalize_source_revisions(source_revisions, witness),
        "candidate": wire_candidate,
        "cursor": None,
        "continuation": wire_continuation,
        "witness": witness,
    }
    _require_record_size({"scheduler_observe_evidence": evidence}, "scheduler_observe_evidence")
    return evidence


def selection_result_to_project_io_result(
    request: ProjectIORequest,
    result: SelectionResult,
    *,
    completed_at: str,
    source_revisions: Mapping[str, int] | None = None,
) -> ProjectIOResult:
    """Wrap a SelectionResult into a size-checked ``scheduler_observe`` ProjectIOResult."""
    if not isinstance(request, ProjectIORequest):
        raise ValueError("request must be a ProjectIORequest.")
    if request.operation_kind != "scheduler_observe":
        raise ValueError(f"Expected scheduler_observe request, got {request.operation_kind!r}.")
    evidence = selection_result_to_wire(result, source_revisions=source_revisions)
    return ProjectIOResult(
        request=request,
        status="completed",
        reason_code=None,
        completed_at=completed_at,
        evidence=evidence,
    )


def wire_to_selection_result(wire: ProjectIOResult | Mapping[str, Any]) -> SelectionResult:
    """Decode a ProjectIOResult, envelope, or ``scheduler_observe`` evidence into SelectionResult."""
    if isinstance(wire, ProjectIOResult):
        if wire.request.operation_kind != "scheduler_observe":
            raise ValueError(f"Expected scheduler_observe result, got {wire.request.operation_kind!r}.")
        if wire.status != "completed":
            raise ValueError(f"Cannot decode non-completed ProjectIOResult status {wire.status!r}.")
        evidence = wire.evidence
    elif isinstance(wire, Mapping) and set(wire) == {"project_io_result"}:
        return wire_to_selection_result(ProjectIOResult.from_dict(wire))
    elif isinstance(wire, Mapping):
        evidence = wire
    else:
        raise ValueError("wire must be a ProjectIOResult or mapping.")

    _require_exact_keys(evidence, _EVIDENCE_KEYS, "ranked scheduler_observe evidence")
    if evidence.get("scheduling_model") != "ranked_queue_v1":
        raise ValueError("scheduler_observe evidence must declare scheduling_model='ranked_queue_v1'.")
    if evidence["outcome"] not in {"candidate", "none"}:
        raise ValueError("scheduler_observe outcome is invalid.")
    reason = evidence["reason"]
    if reason not in _OBSERVATION_REASONS:
        raise ValueError("scheduler_observe reason is invalid.")
    if evidence["cursor"] is not None:
        raise ValueError("ranked scheduler_observe cursor must be null.")

    revisions = dict(_require_mapping(evidence["source_revisions"], "scheduler_observe source_revisions"))
    if not set(revisions).issubset({"ready_v3_index"}):
        raise ValueError("scheduler_observe source_revisions has unknown fields.")
    if "ready_v3_index" in revisions:
        _require_nonnegative_int(revisions["ready_v3_index"], "source_revisions.ready_v3_index")

    raw_witness = evidence["witness"]
    if raw_witness is not None and not isinstance(raw_witness, Mapping):
        raise ValueError("scheduler_observe witness must be an object or null.")

    raw_continuation = evidence["continuation"]
    raw_candidate = evidence["candidate"]

    _require_record_size({"scheduler_observe_evidence": _json_copy(evidence)}, "scheduler_observe_evidence")

    outcome: SelectionOutcome
    if evidence["outcome"] == "candidate":
        if reason != "candidate_ready":
            raise ValueError("candidate observation must use candidate_ready reason.")
        if raw_candidate is None:
            raise ValueError("candidate observation requires a candidate.")
        if raw_continuation is not None:
            raise ValueError("candidate observation must not carry a continuation.")
        candidate, queue_evidence = _wire_to_candidate(raw_candidate)
        outcome = Selected(candidate=candidate, queue_evidence=queue_evidence)
    else:
        if raw_candidate is not None:
            raise ValueError("no-candidate observation must not contain a candidate.")
        if reason == "candidate_ready":
            raise ValueError("empty observation cannot use candidate_ready reason.")
        if reason == "slice_exhausted":
            if not isinstance(raw_continuation, Mapping):
                raise ValueError("slice_exhausted observation requires a continuation mapping.")
            outcome = BudgetExhausted(next_continuation=_freeze_json(raw_continuation))
        else:
            if raw_continuation is not None:
                raise ValueError(f"{reason} observation must not carry a continuation.")
            if reason == "no_candidate":
                outcome = Exhausted()
            elif reason == "no_free_capacity":
                outcome = NoFreeCapacity()
            elif reason == "ready_index_inactive":
                outcome = RepairRequired(scope=RepairScope.INDEX_REBUILD)
            elif reason == "ready_v3_dirty":
                outcome = RepairRequired(scope=RepairScope.DIRTY_RECOVERY)
            else:
                outcome = Unresolved(reason="candidate_unresolved")

    frozen_witness = _freeze_json(raw_witness) if raw_witness is not None else None
    maintenance_hint = (
        MappingProxyType({"compaction_needed": True})
        if isinstance(frozen_witness, Mapping) and frozen_witness.get("compaction_needed") is True
        else None
    )
    return SelectionResult(
        outcome=outcome,
        witness=frozen_witness,
        maintenance_hint=maintenance_hint,
    )
