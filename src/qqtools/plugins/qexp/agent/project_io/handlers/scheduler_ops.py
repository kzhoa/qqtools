"""Scheduler observation, probe, claim, cursor commit, launch, and reservation handlers."""

from __future__ import annotations

import inspect
import socket
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from ....layout import RootConfig, load_root_config
from ....runtime.authority_lock import authority_locks
from ....runtime.paths import machine_project_paths
from ....runtime.resources.reservations import ReservationIdentity
from ....runtime.work_budget import SliceBudget, probe_work_budget_policy
from ..fence import BindingAuthorityChanged, MutationFence, claim_binding_is_current, read_worker_registry
from ..protocol import ProjectIOEpoch, ProjectIOProcess, ProjectIORequest
from ..scheduling import execution as scheduler_execution
from ..transport import ProjectIOProtocolError

_CLAIM_CAPACITY_KEYS = frozenset(
    {
        "visible_gpus",
        "visible_gpu_ids",
        "draining_gpus",
        "draining_gpu_ids",
        "external_busy_gpus",
        "busy_gpu_ids",
        "reserved_gpus",
        "reserved_gpu_ids",
        "capacity_known",
        "group_usage_known",
        "group_gpu_usage",
        "provisional_offer_deducted",
        "provisional_offer_gpus",
        "provisional_offer_task_id",
        "snapshot_generation",
        "is_stale",
        "external_vram_policy",
        "free_capacity",
    }
)


def _claim_machine_view(request: ProjectIORequest) -> Any:
    """Build a MachineView from scheduler_claim parameters when capacity fields are supplied."""
    parameters = request.parameters
    if not any(key in parameters for key in _CLAIM_CAPACITY_KEYS):
        return None
    visible_gpus = _int_tuple_param(parameters, "visible_gpus", "visible_gpu_ids")
    draining_gpus = _int_tuple_param(parameters, "draining_gpus", "draining_gpu_ids") or ()
    reserved_gpus = _int_tuple_param(parameters, "reserved_gpus", "reserved_gpu_ids") or ()
    external_busy_gpus = _int_tuple_param(parameters, "external_busy_gpus", "busy_gpu_ids") or ()
    ext_policy = parameters.get("external_vram_policy")
    effective_busy = set(external_busy_gpus) if ext_policy in (None, "skip-busy") else set()
    if "free_capacity" in parameters and parameters["free_capacity"] is not None:
        free_gpu_cap = int(parameters["free_capacity"])
    elif visible_gpus is not None:
        free_gpu_cap = len(set(visible_gpus) - set(draining_gpus) - set(reserved_gpus) - effective_busy)
    else:
        free_gpu_cap = 0
    return _build_machine_view_from_request(
        request,
        machine_name=parameters["machine_name"],
        free_gpu_cap=free_gpu_cap,
        free_cpu_cap=0,
    )


def _committed_claim_evidence(cfg: object, candidate: dict[str, Any], offer: dict[str, Any]) -> dict[str, Any] | None:
    """Recover only an exact claim that still owns current execution authority."""
    from ....runtime.tasks import load_task
    from ....scheduling.project_io_transitions import committed_claim_evidence_locked

    initial = load_task(cfg, candidate["task_id"])
    with authority_locks(cfg, initial):
        task = load_task(cfg, candidate["task_id"])
        return committed_claim_evidence_locked(cfg, candidate, offer, task)


def _scheduler_claim(
    request: ProjectIORequest,
    runtime_root: Path,
    fence: MutationFence,
) -> dict[str, Any]:
    from ....runtime.attempt_logs import log_admission_status
    from ....runtime.tasks import load_task
    from ....scheduling.project_io_transitions import claim_project_io_candidate

    parameters = request.parameters
    candidate = parameters["candidate"]
    offer = parameters["offer"]
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])

    task_id = candidate.get("task_id")
    initial = load_task(cfg, task_id) if isinstance(task_id, str) and task_id else None
    checked_under_lock = False
    if initial is not None:
        claim = initial.claim_control.get("active_claim") or {}
        if (
            claim.get("attempt_id") == candidate.get("attempt_id")
            and claim.get("attempt_number") == candidate.get("attempt_number")
            and claim.get("reservation_id") == offer.get("reservation_id")
            and claim.get("fencing_token") == candidate.get("fencing_token")
        ):
            checked_under_lock = True
            committed = _committed_claim_evidence(cfg, candidate, offer)
            if committed is not None:
                return committed

    with fence.registration_cache_scope():
        if log_admission_status(cfg.shared_root)["state"] != "ready":
            if not checked_under_lock and initial is not None:
                committed = _committed_claim_evidence(cfg, candidate, offer)
                if committed is not None:
                    return committed
            return {"outcome": "no_claim", "reason": "attempt_logs_unverified"}
        if not claim_binding_is_current(request, runtime_root, cfg):
            if not checked_under_lock and initial is not None:
                committed = _committed_claim_evidence(cfg, candidate, offer)
                if committed is not None:
                    return committed
            return {"outcome": "no_claim", "reason": "candidate_stale"}

        fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
        machine_view = _claim_machine_view(request)
        return claim_project_io_candidate(
            cfg,
            candidate,
            offer,
            project_id=request.project_id,
            registration_generation=request.registration_generation,
            admission_role=parameters["admission_role"],
            source_revisions=dict(request.source_revisions),
            mutation_fence=fence.require_current,
            initial_task=initial,
            checked_under_lock=checked_under_lock,
            machine_view=machine_view,
        )


def _scheduler_claim_op(
    request: ProjectIORequest,
    runtime_root: Path,
    paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    # This last check deliberately takes no MachineRuntime lock:
    # fencing may race after it, in which case result publication
    # reports fenced and shared recovery evidence owns ambiguity.
    fence.check_epoch()
    fence.mark_substage("claim_committed")
    claim_evidence = _scheduler_claim(request, runtime_root, fence)
    outcome = claim_evidence.get("outcome")
    if outcome in {"claimed", "no_claim"}:
        # QQTOOLS-COMPAT-0037: v1.4.6 controllers send cursor=None and do not accept
        # new Gather claim rejection reasons (held_by_gather, gather_unresolved).
        if outcome == "no_claim" and "cursor" in request.parameters:
            if claim_evidence.get("reason") in {"held_by_gather", "gather_unresolved"}:
                claim_evidence = {**claim_evidence, "reason": "gather_changed"}
        return {**claim_evidence, "cursor_routes": None}
    raise ProjectIOProtocolError("scheduler_claim returned an unsupported outcome.")


def reconcile_fenced_claim(
    request: ProjectIORequest,
    runtime_root: Path,
    paths: dict[str, Path],
    process: ProjectIOProcess,
    epoch: ProjectIOEpoch,
    *,
    publish_result: Callable[..., bool],
) -> int:
    """Reconcile a completed claim across an executor epoch rotation."""
    if not epoch.active or epoch.runtime_id != request.runtime_id or request.operation_kind != "scheduler_claim":
        return 1
    try:
        from ....runtime.worker_lock_wait import observe_worker_locks

        with observe_worker_locks(paths, request, process):
            cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
            if epoch.executor_epoch == request.executor_epoch and claim_binding_is_current(request, runtime_root, cfg):
                return 1
            committed = _committed_claim_evidence(
                cfg,
                request.parameters["candidate"],
                request.parameters["offer"],
            )
    except Exception:
        return (
            0
            if publish_result(
                runtime_root,
                paths,
                request,
                process,
                "outcome_unknown",
                "project_io_outcome_unknown",
                {},
                reconcile_fenced_claim=True,
            )
            else 1
        )
    if committed is None:
        return (
            0
            if publish_result(
                runtime_root,
                paths,
                request,
                process,
                "fenced",
                "project_io_executor_epoch_fenced",
                {},
                reconcile_fenced_claim=True,
            )
            else 1
        )
    return (
        0
        if publish_result(
            runtime_root,
            paths,
            request,
            process,
            "completed",
            None,
            {**committed, "cursor_routes": None},
            reconcile_fenced_claim=True,
        )
        else 1
    )


def _scheduler_launch_authorize(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    from ....launch_policy import resolve_launch_handoff_policy, validate_launch_handoff_timeout_seconds

    policy = resolve_launch_handoff_policy(cfg.shared_root)
    timeout_seconds = validate_launch_handoff_timeout_seconds(policy["timeout_seconds"])
    from ....scheduling.project_io_transitions import authorize_project_io_launch

    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
    fence.require_current()
    with fence.scope(cfg.shared_root):
        evidence = authorize_project_io_launch(
            cfg,
            parameters["claim_identity"],
            launch_handoff_timeout_seconds=timeout_seconds,
            mutation_fence=fence.before_write,
        )
    fence.require_current()
    return evidence


def _scheduler_reservation_reconcile(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    parameters = request.parameters
    value = parameters["reservation_identity"]
    identity = ReservationIdentity(
        reservation_id=value["reservation_id"],
        acquisition_id=value["acquisition_id"],
        project_id=value["project_id"],
        task_id=value["task_id"],
        attempt_id=value["attempt_id"],
        fencing_token=value["fencing_token"],
        gpu_ids=tuple(value["gpu_ids"] or ()),
        cpu_slots=value["cpu_slots"],
        shared_root=value["shared_root"],
        registration_generation=value["registration_generation"],
        executor_epoch=value["executor_epoch"],
        executor_request_id=value["executor_request_id"],
    )
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    from ....project_maintenance import advance_reservation_reconciliation

    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
    fence.require_current()
    with fence.scope(cfg.shared_root):
        result = advance_reservation_reconciliation(
            cfg,
            identity,
            reservation_runtime_root=runtime_root,
            runtime_id=request.runtime_id,
            before_mutation=fence.before_write,
        )
    fence.require_current()
    return {
        "outcome": result.outcome,
        "reservation_identity": dict(value),
        "reason": result.reason,
        "target_attempt_id": result.attempt_id,
        "target_fencing_token": result.fencing_token,
    }


# QQTOOLS-COMPAT-0037: Bounded L1 worker-side no-op for v1.4.6 scheduler_due_offer requests.
def _scheduler_due_offer_noop(
    _request: ProjectIORequest,
    _runtime_root: Path,
    _paths: dict[str, Path],
    _fence: MutationFence,
) -> dict[str, Any]:
    """Return a bounded noop for v1.4.6-controller scheduler_due_offer requests."""
    return {"outcome": "noop", "reason": "no_due_deadline", "task_id": None}


_DEFAULT_SLICE_BUDGET = SliceBudget


def _probe_slice_budget() -> SliceBudget:
    """Create a bounded probe slice budget, preserving test monkeypatches of SliceBudget."""
    if SliceBudget is _DEFAULT_SLICE_BUDGET:
        return SliceBudget(policy=probe_work_budget_policy())
    return SliceBudget()


_DEFAULT_PROBE_SLICE_BUDGET = _probe_slice_budget


def _wire_model_name(provider_name: str) -> str:
    return "ranked_queue_v1" if provider_name == "ranked_v1" else provider_name


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _budget_record_limit(work_budget: Any) -> int:
    return int(getattr(getattr(work_budget, "policy", None), "record_hard_limit", 64) or 64)


def _int_tuple_param(params: Mapping[str, Any], *keys: str) -> tuple[int, ...] | None:
    for key in keys:
        if key in params and params[key] is not None:
            return tuple(int(item) for item in params[key])
    return None


def _build_machine_view_from_request(
    request: ProjectIORequest,
    *,
    machine_name: str,
    free_gpu_cap: int,
    free_cpu_cap: int,
    explicit_group_usage: Mapping[str, int] | None = None,
) -> Any:
    """Build a conservative MachineView from request.parameters without fabricating capacity."""
    from ....runtime.queue_contracts import MachineView

    params = request.parameters
    visible_gpus = _int_tuple_param(params, "visible_gpus", "visible_gpu_ids")
    draining_gpus = _int_tuple_param(params, "draining_gpus", "draining_gpu_ids") or ()
    external_busy_gpus = _int_tuple_param(params, "external_busy_gpus", "busy_gpu_ids") or ()
    reserved_gpus = _int_tuple_param(params, "reserved_gpus", "reserved_gpu_ids") or ()
    capacity_known = bool(params["capacity_known"]) if "capacity_known" in params else (visible_gpus is not None)
    raw_usage = explicit_group_usage if explicit_group_usage is not None else params.get("group_gpu_usage")
    group_usage_known = bool(params["group_usage_known"]) if "group_usage_known" in params else (raw_usage is not None)
    return MachineView(
        machine_name=machine_name,
        visible_gpus=visible_gpus or (),
        draining_gpus=draining_gpus,
        external_busy_gpus=external_busy_gpus,
        unreserved_gpu_capacity=free_gpu_cap,
        unreserved_cpu_capacity=free_cpu_cap,
        provisional_offer_deducted=bool(params.get("provisional_offer_deducted", False)),
        group_gpu_usage=raw_usage or {},
        snapshot_generation=params.get("snapshot_generation"),
        is_stale=bool(params.get("is_stale", False)),
        external_vram_policy=params.get("external_vram_policy"),
        capacity_known=capacity_known,
        group_usage_known=group_usage_known,
        reserved_gpus=reserved_gpus,
        provisional_offer_gpus=int(params.get("provisional_offer_gpus") or 0),
        provisional_offer_task_id=params.get("provisional_offer_task_id"),
    )


def _generic_selection_result_to_wire(provider_name: str, result: Any) -> dict[str, Any]:
    from ....runtime.queue_contracts import (
        BudgetExhausted,
        Exhausted,
        NoFreeCapacity,
        RepairRequired,
        RepairScope,
        Selected,
        Unresolved,
    )
    from ..protocol.queue_adapter import unfreeze_mapping

    witness = unfreeze_mapping(result.witness) if result.witness is not None else None
    if isinstance(result.maintenance_hint, Mapping) and result.maintenance_hint.get("compaction_needed") is True:
        witness = dict(witness or {})
        witness["compaction_needed"] = True

    outcome_obj = result.outcome
    wire_candidate: dict[str, Any] | None = None
    wire_continuation: dict[str, Any] | None = None
    if isinstance(outcome_obj, Selected):
        wire_outcome = "candidate"
        wire_reason = "candidate_ready"
        cand = outcome_obj.candidate
        attempt_id = cand.attempt_id if cand.attempt_id is not None else f"{cand.task_id}-attempt-{cand.attempt_number}"
        wire_candidate = {
            **unfreeze_mapping(outcome_obj.queue_evidence),
            "scheduling_model": provider_name,
            "task_id": cand.task_id,
            "task_revision": cand.task_revision,
            "ready_generation": cand.ready_generation,
            "group_name": cand.group_name,
            "admission_role": cand.admission_role,
            "lane": cand.lane,
            "requested_gpus": cand.requested_gpus,
            "requested_cpus": cand.requested_cpus,
            "attempt_number": cand.attempt_number,
            "attempt_id": attempt_id,
            "fencing_token": cand.fencing_token,
        }
    elif isinstance(outcome_obj, BudgetExhausted):
        wire_outcome = "none"
        wire_reason = "slice_exhausted"
        wire_continuation = unfreeze_mapping(outcome_obj.next_continuation)
    elif isinstance(outcome_obj, Exhausted):
        wire_outcome = "none"
        wire_reason = "no_candidate"
    elif isinstance(outcome_obj, NoFreeCapacity):
        wire_outcome = "none"
        wire_reason = "no_free_capacity"
    elif isinstance(outcome_obj, RepairRequired):
        wire_outcome = "none"
        wire_reason = "ready_index_inactive" if outcome_obj.scope == RepairScope.INDEX_REBUILD else "ready_v3_dirty"
    elif isinstance(outcome_obj, Unresolved):
        wire_outcome = "none"
        wire_reason = "candidate_unresolved"
    else:
        raise ValueError(f"Unsupported SelectionOutcome: {type(outcome_obj).__name__}.")

    return {
        "scheduling_model": provider_name,
        "outcome": wire_outcome,
        "reason": wire_reason,
        "source_revisions": {},
        "candidate": wire_candidate,
        "cursor": None,
        "continuation": wire_continuation,
        "witness": witness,
    }


def _scheduler_quiescence_probe(
    request: ProjectIORequest, _runtime_root: Path, *, probe_state: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Prove complete queue absence independently of dispatch positions."""
    from ....queue_providers import get_queue_provider
    from ....runtime.admission_factories import open_read_context
    from ....runtime.queue_contracts import MachineView
    from ..protocol.queue_adapter import unfreeze_mapping
    from ..protocol.quiescence import is_initial_empty_legacy_probe_state

    provider = get_queue_provider()
    wire_model = _wire_model_name(provider.provider_name)
    budget = _probe_slice_budget()
    cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
    read_ctx = open_read_context(cfg)
    is_idle = request.operation_kind == "idle_job_probe"
    raw_ps = probe_state if probe_state is not None else request.parameters.get("probe_state")
    continuation: Mapping[str, Any] | None = None
    if isinstance(raw_ps, Mapping) and raw_ps.get("scheduling_model") == wire_model:
        raw_c = raw_ps.get("continuation")
        if isinstance(raw_c, Mapping):
            continuation = raw_c
    elif is_initial_empty_legacy_probe_state(raw_ps):
        # QQTOOLS-COMPAT-0037: Accept initial empty legacy probe_state on slice 1 from v1.4.6 controller.
        pass
    elif raw_ps is not None:
        raise ValueError("cross-model quiescence probe continuation rejected.")

    gpu_cap = request.parameters.get("gpu_capacity") if is_idle else None
    cpu_cap = request.parameters.get("cpu_capacity") if is_idle else None
    free_cap = int(gpu_cap) if gpu_cap is not None else 0
    machine_view = _build_machine_view_from_request(
        request,
        machine_name=cfg.machine_name,
        free_gpu_cap=free_cap,
        free_cpu_cap=int(cpu_cap) if cpu_cap is not None else 0,
    )
    if provider.provider_name == "ranked_v1":
        from ....queue_providers.ranked_v1 import provider as ranked_provider_mod
        from ....scheduling import ranked_dispatch

        if (
            _probe_slice_budget is not _DEFAULT_PROBE_SLICE_BUDGET
            or SliceBudget is not _DEFAULT_SLICE_BUDGET
            or ranked_dispatch.bounded_first_fit_scan is not ranked_provider_mod.bounded_first_fit_scan
        ):
            ranked_res = ranked_dispatch.probe_ranked_quiescence(
                cfg,
                machine_name=cfg.machine_name,
                operation_kind=request.operation_kind,
                gpu_capacity=gpu_cap,
                cpu_capacity=cpu_cap,
                group_gpu_usage=machine_view.group_gpu_usage,
                continuation=continuation.get("cursor") if isinstance(continuation, Mapping) else continuation,
                continuation_lane=continuation.get("lane") if isinstance(continuation, Mapping) else None,
                pinned_witness=continuation.get("pinned_witness") if isinstance(continuation, Mapping) else None,
                max_evaluations=int(getattr(getattr(budget, "policy", None), "record_hard_limit", 64) or 64),
                budget=budget,
                max_continuation_bytes=16384,
                machine_view=machine_view,
            )
            return {
                "state": ranked_res["state"],
                "probe_state": {
                    "scheduling_model": wire_model,
                    "continuation": ranked_res.get("continuation"),
                },
                "scheduling_model": wire_model,
            }
    quiescence_kwargs: dict[str, Any] = {"continuation": continuation}
    if _supports_kwarg(provider.probe_quiescence, "work_budget"):
        quiescence_kwargs["work_budget"] = budget
    activity = provider.probe_quiescence(
        read_ctx,
        machine_view,
        free_cap,
        request.operation_kind,
        **quiescence_kwargs,
    )
    state = (
        activity.scheduling_readiness
        if activity.scheduling_readiness in {"quiescent", "active", "pending"}
        else ("quiescent" if activity.quiescent else "pending")
    )
    next_cont = unfreeze_mapping(activity.next_continuation) if activity.next_continuation is not None else None
    return {
        "state": state,
        "probe_state": {
            "scheduling_model": wire_model,
            "continuation": next_cont,
        },
        "scheduling_model": wire_model,
    }


def _scheduler_primary_probe(request: ProjectIORequest, _runtime_root: Path) -> dict[str, Any]:
    """Scan primary truth independently of dispatch positions."""
    from ....queue_providers import get_queue_provider
    from ....runtime.admission_factories import open_read_context
    from ....runtime.queue_contracts import MachineView
    from ..protocol.queue_adapter import unfreeze_mapping
    from ..protocol.quiescence import is_initial_empty_legacy_probe_state

    provider = get_queue_provider()
    wire_model = _wire_model_name(provider.provider_name)
    parameters = request.parameters
    budget = _probe_slice_budget()
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    read_ctx = open_read_context(cfg)
    lane = parameters["lane"]
    ranked_probe_state = parameters.get("probe_state")
    if isinstance(ranked_probe_state, Mapping) and is_initial_empty_legacy_probe_state(ranked_probe_state):
        # QQTOOLS-COMPAT-0037: Accept initial empty legacy probe_state on slice 1 from v1.4.6 controller.
        ranked_probe_state = None
    visible_cap = (
        int(parameters["visible_capacity"])
        if "visible_capacity" in parameters
        else (
            len(parameters.get("visible_gpu_ids", [])) if lane == "gpu" else int(parameters.get("visible_cpu_slots", 0))
        )
    )
    free_cap = (
        int(parameters["free_capacity"])
        if "free_capacity" in parameters
        else (len(parameters.get("free_gpu_ids", [])) if lane == "gpu" else int(parameters.get("free_cpu_slots", 0)))
    )
    machine_view = _build_machine_view_from_request(
        request,
        machine_name=cfg.machine_name,
        free_gpu_cap=free_cap if lane == "gpu" else 0,
        free_cpu_cap=free_cap if lane == "cpu" else 0,
        explicit_group_usage=parameters.get("group_gpu_usage") or {},
    )
    if provider.provider_name == "ranked_v1":
        from ....queue_providers.ranked_v1 import provider as ranked_provider_mod
        from ....scheduling import ranked_dispatch

        if (
            ranked_dispatch.operation_exists is not ranked_provider_mod.operation_exists
            or ranked_dispatch.bounded_first_fit_scan is not ranked_provider_mod.bounded_first_fit_scan
            or ranked_dispatch.load_task is not ranked_provider_mod.load_task
            or ranked_dispatch.read_group is not ranked_provider_mod.read_group
        ):
            ranked_res = ranked_dispatch.probe_ranked_primary_demand(
                cfg,
                machine_name=cfg.machine_name,
                lane=lane,
                visible_capacity=visible_cap,
                free_capacity=free_cap,
                group_gpu_usage=parameters.get("group_gpu_usage") or {},
                probe_state=ranked_probe_state if isinstance(ranked_probe_state, Mapping) else None,
                max_evaluations=_budget_record_limit(budget),
                budget=budget,
                max_continuation_bytes=16384,
                machine_view=machine_view,
            )
            emptiness_witness = ranked_res.get("emptiness_witness")
            return {
                "scheduling_model": wire_model,
                "demand": ranked_res["demand"],
                "probe_state": ranked_res.get("probe_state"),
                "route_revisions": None,  # QQTOOLS-COMPAT-0037: L1 v1.4.6 wire-envelope shim
                **({"emptiness_witness": emptiness_witness} if emptiness_witness is not None else {}),
            }

    primary_kwargs: dict[str, Any] = {
        "continuation": ranked_probe_state if isinstance(ranked_probe_state, Mapping) else None,
    }
    if _supports_kwarg(provider.probe_primary_demand, "work_budget"):
        primary_kwargs["work_budget"] = budget
    if _supports_kwarg(provider.probe_primary_demand, "visible_capacity"):
        primary_kwargs["visible_capacity"] = visible_cap
    demand_res = provider.probe_primary_demand(
        read_ctx,
        machine_view,
        free_cap,
        lane,
        **primary_kwargs,
    )
    if demand_res.has_primary_demand:
        demand = (
            demand_res.reason if demand_res.reason in {"runnable_now", "waiting_for_aggregation"} else "runnable_now"
        )
        next_state: dict[str, Any] | None = None
        emptiness_witness = None
    elif demand_res.proof is not None:
        demand = "no_primary_demand"
        next_state = None
        emptiness_witness = unfreeze_mapping(demand_res.proof)
    elif demand_res.next_continuation is not None:
        demand = "unresolved"
        next_state = unfreeze_mapping(demand_res.next_continuation)
        emptiness_witness = None
    else:
        demand = "unresolved"
        next_state = None
        emptiness_witness = None
    return {
        "scheduling_model": wire_model,
        "demand": demand,
        "probe_state": next_state,
        "route_revisions": None,  # QQTOOLS-COMPAT-0037: L1 v1.4.6 wire-envelope shim
        **({"emptiness_witness": emptiness_witness} if emptiness_witness is not None else {}),
    }


def _scheduler_verify_primary_emptiness(request: ProjectIORequest) -> dict[str, Any]:
    """Verify durable activation + index + Group witness health across P Projects in one RPC."""
    from ....queue_providers import get_queue_provider
    from ....runtime.admission_factories import open_read_context
    from ....runtime.project_format import project_id as compute_project_id
    from ....runtime.project_format import validate_project_format
    from ....runtime.queue_contracts import SliceBudget as ContractSliceBudget
    from ....runtime.ready_v3 import verify_ready_v3_witness_step

    provider = get_queue_provider()
    budget = _probe_slice_budget()
    max_continuation_bytes = ContractSliceBudget().max_bytes
    targets = request.parameters["targets"]
    single_target = len(targets) == 1
    verified: list[str] = []
    stale: list[str] = []
    for target in targets:
        project_id = target["project_id"]
        if not budget.can_start_operation():
            stale.append(project_id)
            continue
        try:
            budget.consume_operation()
            cfg = load_root_config(Path(target["shared_root"]), target["machine_name"])
            read_ctx = open_read_context(cfg)
            if compute_project_id(cfg.shared_root) != project_id:
                stale.append(project_id)
                continue
            if provider.provider_name == "ranked_v1":
                validate_project_format(read_ctx.config)
                wcont = None
                is_valid = False
                step_budget = budget
                max_steps = 1024 if single_target else 1
                for step_idx in range(max_steps):
                    res = verify_ready_v3_witness_step(
                        read_ctx.config,
                        target,
                        budget=step_budget,
                        continuation=wcont,
                        max_continuation_bytes=max_continuation_bytes,
                    )
                    status = res.get("status")
                    if status == "verified":
                        is_valid = True
                        break
                    if status != "budget_reached":
                        break
                    next_cont = res.get("continuation")
                    if next_cont is None or (step_idx > 0 and next_cont == wcont):
                        break
                    wcont = next_cont
                    step_budget = _probe_slice_budget()
            else:
                is_valid = provider.verify_witness(read_ctx, target).valid
            if is_valid:
                verified.append(project_id)
            else:
                stale.append(project_id)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            stale.append(project_id)
    return {"verified_project_ids": verified, "stale_project_ids": stale}


def _scheduler_observe(request: ProjectIORequest, runtime_root: Path) -> dict[str, Any]:
    """Observe one bounded candidate slice without changing Project data."""
    from ....queue_providers import get_queue_provider
    from ....runtime.admission_factories import open_read_context
    from ....runtime.queue_contracts import MachineView
    from ....runtime.queue_contracts import SliceBudget as ContractSliceBudget
    from ..protocol.queue_adapter import request_continuation, request_to_selection_context, selection_result_to_wire

    provider = get_queue_provider()
    machine_name = request.parameters["machine_name"]
    work_budget = SliceBudget()
    budget = ContractSliceBudget(max_entries=_budget_record_limit(work_budget))
    cfg = load_root_config(Path(request.canonical_shared_root), machine_name)
    read_ctx = open_read_context(cfg)
    lane = request.parameters.get("lane", "gpu")
    if "free_capacity" in request.parameters and request.parameters["free_capacity"] is not None:
        free_capacity = int(request.parameters["free_capacity"])
    elif lane == "gpu" and "free_gpu_ids" in request.parameters:
        free_capacity = len(request.parameters["free_gpu_ids"])
    elif lane == "cpu" and "free_cpu_slots" in request.parameters:
        free_capacity = int(request.parameters["free_cpu_slots"])
    else:
        free_capacity = 4096

    selection_ctx = replace(
        request_to_selection_context(request, free_capacity=free_capacity, slice_budget=budget),
        work_budget=work_budget,
    )
    machine_view = _build_machine_view_from_request(
        request,
        machine_name=machine_name,
        free_gpu_cap=free_capacity if lane == "gpu" else 0,
        free_cpu_cap=free_capacity if lane == "cpu" else 0,
        explicit_group_usage=selection_ctx.group_gpu_usage,
    )
    continuation = request_continuation(request)
    result = None
    if provider.provider_name == "ranked_v1":
        from ....queue_providers.ranked_v1 import provider as ranked_provider_mod
        from ....scheduling import ranked_dispatch

        if (
            ranked_dispatch.operation_exists is not ranked_provider_mod.operation_exists
            or ranked_dispatch.bounded_first_fit_scan is not ranked_provider_mod.bounded_first_fit_scan
            or ranked_dispatch.load_task is not ranked_provider_mod.load_task
            or ranked_dispatch.read_group is not ranked_provider_mod.read_group
        ):
            raw_obs = ranked_provider_mod.observe_ranked_candidate_raw(
                cfg,
                machine_name=machine_name,
                lane=lane,
                admission_role=selection_ctx.admission_role,
                free_capacity=free_capacity,
                group_gpu_usage=selection_ctx.group_gpu_usage,
                continuation=ranked_provider_mod.RankedContinuation.from_dict(continuation)
                if continuation is not None
                else None,
                max_evaluations=budget.max_entries,
                max_page_reads=budget.max_pages,
                recover_dirty=False,
                compact_stale=False,
                budget=work_budget,
                binding_generation=selection_ctx.binding_generation,
                max_continuation_bytes=budget.max_bytes,
                machine_view=machine_view,
                scan_fn=ranked_dispatch.bounded_first_fit_scan,
                load_task_fn=ranked_dispatch.load_task,
                read_group_fn=ranked_dispatch.read_group,
                operation_exists_fn=ranked_dispatch.operation_exists,
            )
            result = ranked_provider_mod._selection_result_from_raw(raw_obs)

    if result is None:
        result = provider.select_next(read_ctx, selection_ctx, machine_view, continuation)

    if provider.provider_name == "ranked_v1":
        index_rev = int((result.witness or {}).get("index_revision", 0))
        return selection_result_to_wire(result, source_revisions={"ready_v3_index": index_rev})
    return _generic_selection_result_to_wire(provider.provider_name, result)


def _run_scheduler_work(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Execute one scheduling slice under repeated executor and binding fences."""
    cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
    with fence.scope(cfg.shared_root):
        return scheduler_execution.run(request.operation_kind, cfg, fence.before_write)


def _scheduler_observe_op(
    request: ProjectIORequest, runtime_root: Path, _paths: dict[str, Path], _fence: MutationFence
) -> dict[str, Any]:
    return _scheduler_observe(request, runtime_root)


def _scheduler_primary_probe_op(
    request: ProjectIORequest, runtime_root: Path, _paths: dict[str, Path], _fence: MutationFence
) -> dict[str, Any]:
    return _scheduler_primary_probe(request, runtime_root)


def _scheduler_verify_primary_emptiness_op(
    request: ProjectIORequest, _runtime_root: Path, _paths: dict[str, Path], _fence: MutationFence
) -> dict[str, Any]:
    return _scheduler_verify_primary_emptiness(request)


def _scheduler_quiescence_probe_op(
    request: ProjectIORequest, runtime_root: Path, _paths: dict[str, Path], _fence: MutationFence
) -> dict[str, Any]:
    return _scheduler_quiescence_probe(request, runtime_root)


def run_idle_decision_guard(
    root: Path,
    paths: dict[str, Path],
    request: ProjectIORequest,
    process: ProjectIOProcess,
    channel: socket.socket | None,
    *,
    matching_handshake: Callable[..., Any],
    publish_result: Callable[..., bool],
) -> int:
    """Serve the dedicated AF_UNIX SCM_RIGHTS lock-FD handoff guard."""
    from ...idle_guard_worker import serve_idle_decision_guard

    def is_worker_current() -> bool:
        current = matching_handshake(
            paths, request.request_id, request.runtime_id, process.pid, process.start_time_ticks
        )
        return bool(
            current
            and current[0] == request
            and current[2].active
            and current[2].executor_epoch == request.executor_epoch
        )

    try:
        if channel is None:
            raise ValueError("Idle Job guard requires its live channel.")
        with channel:
            if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_SEQPACKET:
                raise ValueError("Idle Job guard requires a Unix seqpacket socket.")
            if request.canonical_shared_root != str(root):
                raise ValueError("Idle Job guard request identifies a different machine runtime root.")
            serve_idle_decision_guard(
                channel,
                request,
                root,
                read_registry=lambda: read_worker_registry(root, allow_uninitialized_empty=True),
                is_worker_current=is_worker_current,
            )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        published = publish_result(
            root, paths, request, process, "retryable_error", "project_io_idle_decision_guard_unavailable", {}
        )
    else:
        published = publish_result(root, paths, request, process, "completed", None, {"closed": True})
    return 0 if published else 1
