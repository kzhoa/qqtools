"""Scheduler observation, probe, claim, cursor commit, launch, and reservation handlers."""

from __future__ import annotations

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
    if claim_evidence.get("outcome") in {"claimed", "no_claim"}:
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


def _scheduler_quiescence_probe(
    request: ProjectIORequest, _runtime_root: Path, *, probe_state: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Prove complete ready_v3 absence independently of dispatch positions."""
    from ....runtime.project_format import validate_project_format
    from ....scheduling.ranked_dispatch import probe_ranked_quiescence
    from ..protocol.quiescence import is_initial_empty_legacy_probe_state

    budget = _probe_slice_budget()
    cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
    validate_project_format(cfg)
    is_idle = request.operation_kind == "idle_job_probe"
    raw_ps = probe_state if probe_state is not None else request.parameters.get("probe_state")
    ranked_cont = None
    ranked_lane = None
    ranked_pinned_witness = None
    if isinstance(raw_ps, Mapping) and raw_ps.get("scheduling_model") == "ranked_queue_v1":
        raw_c = raw_ps.get("continuation")
        if isinstance(raw_c, Mapping):
            from ....runtime.ready_v3 import RankedContinuation

            if "lane" in raw_c and (raw_c.get("cursor") is None or isinstance(raw_c.get("cursor"), Mapping)):
                ranked_lane = raw_c["lane"]
                raw_cur = raw_c.get("cursor")
                ranked_cont = RankedContinuation.from_dict(raw_cur) if isinstance(raw_cur, Mapping) else None
                raw_pw = raw_c.get("pinned_witness")
                ranked_pinned_witness = dict(raw_pw) if isinstance(raw_pw, Mapping) else None
            else:
                ranked_cont = RankedContinuation.from_dict(raw_c)
    elif is_initial_empty_legacy_probe_state(raw_ps):
        # QQTOOLS-COMPAT-0037: Accept initial empty legacy probe_state on slice 1 from v1.4.6 controller.
        pass
    elif raw_ps is not None:
        raise ValueError("cross-model quiescence probe continuation rejected.")
    ranked_res = probe_ranked_quiescence(
        cfg,
        machine_name=cfg.machine_name,
        operation_kind=request.operation_kind,
        gpu_capacity=request.parameters.get("gpu_capacity") if is_idle else None,
        cpu_capacity=request.parameters.get("cpu_capacity") if is_idle else None,
        continuation=ranked_cont,
        continuation_lane=ranked_lane,
        pinned_witness=ranked_pinned_witness,
        max_evaluations=int(getattr(getattr(budget, "policy", None), "record_hard_limit", 64) or 64),
        budget=budget,
    )
    return {
        "state": ranked_res["state"],
        "probe_state": {
            "scheduling_model": "ranked_queue_v1",
            "continuation": ranked_res.get("continuation"),
        },
        "scheduling_model": "ranked_queue_v1",
    }


def _scheduler_primary_probe(request: ProjectIORequest, _runtime_root: Path) -> dict[str, Any]:
    """Scan primary truth independently of dispatch positions."""
    from ....runtime.project_format import validate_project_format
    from ....scheduling.ranked_dispatch import _is_initial_empty_legacy_probe_state, probe_ranked_primary_demand

    parameters = request.parameters
    budget = _probe_slice_budget()
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    validate_project_format(cfg)
    lane = parameters["lane"]
    ranked_probe_state = parameters.get("probe_state")
    if isinstance(ranked_probe_state, Mapping) and _is_initial_empty_legacy_probe_state(ranked_probe_state):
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
    ranked_res = probe_ranked_primary_demand(
        cfg,
        machine_name=cfg.machine_name,
        lane=lane,
        visible_capacity=visible_cap,
        free_capacity=free_cap,
        group_gpu_usage=parameters.get("group_gpu_usage"),
        probe_state=ranked_probe_state,
        max_evaluations=int(getattr(getattr(budget, "policy", None), "record_hard_limit", 64) or 64),
        budget=budget,
    )
    return {
        "scheduling_model": "ranked_queue_v1",
        "demand": ranked_res["demand"],
        "probe_state": ranked_res["probe_state"],
        "route_revisions": None,  # QQTOOLS-COMPAT-0037: L1 v1.4.6 wire-envelope shim
        **(
            {"emptiness_witness": ranked_res["emptiness_witness"]}
            if ranked_res["emptiness_witness"] is not None
            else {}
        ),
    }


def _scheduler_verify_primary_emptiness(request: ProjectIORequest) -> dict[str, Any]:
    """Verify durable activation + ready_v3 + Group witness health across P Projects in one RPC."""
    from ....runtime.project_format import project_id as compute_project_id
    from ....runtime.project_format import validate_project_format
    from ....scheduling.ranked_dispatch import verify_ranked_primary_emptiness

    budget = _probe_slice_budget()
    verified: list[str] = []
    stale: list[str] = []
    for target in request.parameters["targets"]:
        project_id = target["project_id"]
        if not budget.can_start_operation():
            stale.append(project_id)
            continue
        try:
            budget.consume_operation()
            cfg = load_root_config(Path(target["shared_root"]), target["machine_name"])
            validate_project_format(cfg)
            if compute_project_id(cfg.shared_root) != project_id:
                stale.append(project_id)
                continue
            if verify_ranked_primary_emptiness(cfg, target, budget=budget):
                verified.append(project_id)
            else:
                stale.append(project_id)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            stale.append(project_id)
    return {"verified_project_ids": verified, "stale_project_ids": stale}


def _scheduler_observe(request: ProjectIORequest, runtime_root: Path) -> dict[str, Any]:
    """Observe one bounded candidate slice without changing Project data."""
    from ....runtime.project_format import validate_project_format
    from ....runtime.ready_v3 import RankedContinuation
    from ....scheduling.ranked_dispatch import observe_ranked_candidate

    machine_name = request.parameters["machine_name"]
    budget = SliceBudget()
    cfg = load_root_config(Path(request.canonical_shared_root), machine_name)
    validate_project_format(cfg)
    lane = request.parameters.get("lane", "gpu")
    admission_role = request.parameters.get("admission_role", "primary")
    if "free_capacity" in request.parameters and request.parameters["free_capacity"] is not None:
        free_capacity = int(request.parameters["free_capacity"])
    elif lane == "gpu" and "free_gpu_ids" in request.parameters:
        free_capacity = len(request.parameters["free_gpu_ids"])
    elif lane == "cpu" and "free_cpu_slots" in request.parameters:
        free_capacity = int(request.parameters["free_cpu_slots"])
    else:
        free_capacity = 4096
    raw_cont = request.parameters.get("ranked_continuation")
    cont = RankedContinuation.from_dict(raw_cont) if isinstance(raw_cont, Mapping) else None

    def _observe_mutation_fence() -> None:
        if not claim_binding_is_current(request, runtime_root, cfg):
            raise BindingAuthorityChanged

    res = observe_ranked_candidate(
        cfg,
        machine_name=machine_name,
        lane=lane,
        admission_role=admission_role,
        free_capacity=free_capacity,
        group_gpu_usage=request.parameters.get("group_gpu_usage"),
        continuation=cont,
        max_evaluations=int(getattr(getattr(budget, "policy", None), "record_hard_limit", 64) or 64),
        recover_dirty=False,
        compact_stale=False,
        mutation_fence=_observe_mutation_fence,
        budget=budget,
        binding_generation=request.registration_generation,
    )
    return {
        **res,
        "source_revisions": {"ready_v3_index": int((res.get("witness") or {}).get("index_revision", 0))},
        "cursor": None,
    }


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
