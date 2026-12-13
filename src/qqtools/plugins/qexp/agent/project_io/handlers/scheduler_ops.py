"""Scheduler observation, probe, claim, cursor commit, launch, and reservation handlers."""

from __future__ import annotations

import json
import socket
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from ....domain.policies import task_machine_matches
from ....layout import RootConfig, load_root_config
from ....runtime.authority_lock import authority_locks
from ....runtime.paths import attempt_path, machine_project_paths
from ....runtime.ready import routes as ready_routes
from ....runtime.ready import state as ready_state
from ....runtime.ready.group_members import is_group_ready_member_projection_usable
from ....runtime.ready.index import classify_ready_marker
from ....runtime.ready.records import ReadyMarkerRef
from ....runtime.ready.traversal import (
    ReadyCursor,
    compare_and_commit_ready_cursor,
    load_ready_cursor,
    peek_ready_marker,
)
from ....runtime.resources.reservations import ReservationIdentity
from ....runtime.store import read_json
from ....runtime.work_budget import SliceBudget, probe_work_budget_policy
from ...dispatch_probe import PrimaryProbeSession
from ...primary_probe_transport import decode_probe_session, encode_probe_session
from ..fence import BindingAuthorityChanged, MutationFence, claim_binding_is_current, read_worker_registry
from ..protocol import ProjectIOEpoch, ProjectIOProcess, ProjectIORequest
from ..scheduling import execution as scheduler_execution
from ..scheduling.dependency_scan import DependencyScan
from ..scheduling.stalls import ScanYield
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
    if claim_evidence.get("outcome") == "claimed":
        return {**claim_evidence, "cursor_routes": None}
    if claim_evidence.get("outcome") == "no_claim":
        from ....runtime.project_format import is_ranked_queue_project, validate_project_format

        claim_cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
        validate_project_format(claim_cfg)
        if is_ranked_queue_project(claim_cfg) or request.parameters.get("cursor") is None:
            return {**claim_evidence, "cursor_routes": None}
        fence.mark_substage("cursor_commit_started")
        cursor_evidence = _scheduler_cursor_commit(
            request,
            runtime_root,
            paths,
            fence,
            binding_fence_is_error=True,
            # Rejecting an obsolete observation does not prove
            # the current candidate can be skipped. Re-observe
            # it before advancing past this position.
            should_retain_observed=claim_evidence.get("reason")
            in {
                "attempt_logs_unverified",
                "ready_changed",
                "task_changed",
                "group_changed",
                "admission_role_changed",
            },
        )
        return {**claim_evidence, "cursor_routes": cursor_evidence["routes"]}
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


def _cursor_from_position(
    namespace: str,
    machine_name: str,
    scope: str,
    position: dict[str, Any],
) -> ReadyCursor:
    return ReadyCursor(
        namespace,
        machine_name,
        scope,
        position["catalog_page"],
        position["partition"],
        position["after_name"],
        position["revision"],
    )


def _cursor_position(cursor: ReadyCursor) -> dict[str, Any]:
    return {
        "catalog_page": cursor.catalog_page,
        "partition": cursor.partition,
        "after_name": cursor.after_name,
        "revision": cursor.revision,
    }


def _scheduler_cursor_commit(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
    *,
    binding_fence_is_error: bool = False,
    should_retain_observed: bool = False,
) -> dict[str, Any]:
    """Compare-and-commit both observed route cursors in deterministic order."""
    from ....runtime.project_format import is_ranked_queue_project, validate_project_format

    parameters = request.parameters
    machine_name = parameters["machine_name"]
    cfg = load_root_config(Path(request.canonical_shared_root), machine_name)
    validate_project_format(cfg)
    if is_ranked_queue_project(cfg):
        raise ProjectIOProtocolError("scheduler_cursor_commit is not valid for ranked-queue-v1 Projects.")
    if not claim_binding_is_current(request, runtime_root, cfg):
        if binding_fence_is_error:
            raise BindingAuthorityChanged
        return {"routes": {"home": "stale", "shared": "stale"}}

    cursor = parameters["cursor"]
    namespace = cursor["namespace"]
    outcomes: dict[str, str] = {}
    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    with fence.scope(cfg.shared_root):
        for scope in ("home", "shared"):
            positions = cursor["routes"][scope]
            observed = _cursor_from_position(namespace, machine_name, scope, positions["observed"])
            next_cursor = (
                observed
                if should_retain_observed
                else _cursor_from_position(namespace, machine_name, scope, positions["next"])
            )
            outcomes[scope] = compare_and_commit_ready_cursor(
                cfg,
                namespace,
                scope,
                observed,
                next_cursor,
                mutation_guard=fence.before_write,
            )
    return {"routes": outcomes}


def _ready_reference_revisions(cfg: object, reference: ReadyMarkerRef) -> tuple[int, int]:
    """Read the exact catalog and partition revisions named by one reference."""
    route_key = ready_routes.route_key(reference.queue_scope, cfg.machine_name)
    catalog = read_json(ready_routes.catalog_path(cfg.shared_root, route_key, reference.catalog_page))["ready_catalog"]
    if (
        catalog.get("route") != route_key
        or catalog.get("page") != reference.catalog_page
        or type(catalog.get("revision")) is not int
        or reference.partition not in catalog.get("partitions", [])
    ):
        raise ValueError("ready catalog changed while observing a candidate.")
    partition = read_json(
        ready_routes.partition_record_path(
            cfg.shared_root,
            reference.queue_scope,
            cfg.machine_name,
            reference.partition,
        )
    )["ready_partition"]
    if (
        partition.get("route") != route_key
        or partition.get("partition") != reference.partition
        or partition.get("catalog_page") != reference.catalog_page
        or type(partition.get("revision")) is not int
        or reference.marker_name not in partition.get("slots", [])
    ):
        raise ValueError("ready partition changed while observing a candidate.")
    return catalog["revision"], partition["revision"]


def _dependency_scan(
    request: ProjectIORequest, cfg: RootConfig, runtime_root: Path, budget: SliceBudget
) -> DependencyScan:
    namespace = "-".join(str(request.parameters.get(key, "default")) for key in ("lane", "admission_role"))
    directory = (
        machine_project_paths(runtime_root, request.project_id)["root"]
        / "dependency-scans"
        / request.operation_kind
        / namespace
    )
    binding = json.dumps(
        [
            request.canonical_shared_root,
            request.registration_generation,
            request.executor_epoch,
            request.registry_revision,
        ]
    )
    return DependencyScan(cfg, directory, binding, budget)


def _scheduler_candidate(
    request: ProjectIORequest,
    cfg: object,
    reference: ReadyMarkerRef,
    cursor: ReadyCursor,
    *,
    scan_dependencies: DependencyScan,
    is_quiescence_probe: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, int], str | None]:
    """Project exact eligible Task and Group truth into a bounded candidate record."""
    classification = classify_ready_marker(cfg, reference, read_only=True, scan_dependencies=scan_dependencies)
    if classification.classification == "permanently_stale":
        return None, {}, None
    if classification.classification == "temporarily_unavailable":
        if request.operation_kind in {"idle_job_probe", "scheduling_readiness_publish"}:
            if classification.reason in {"dependency_waiting", "dependency_blocked"}:
                return None, {}, "locally_ineligible"
            if classification.reason == "group_paused" and classification.task is not None:
                from ....runtime.group_namespace import read_group

                group = read_group(cfg.shared_root, classification.task.group_name)["group"]
                if group.get("dispatch_state") == "paused":
                    return None, {}, "locally_ineligible"
        if classification.reason == "dependency_pending":
            return None, {}, "dependency_pending"
        if classification.reason.startswith("dependency_"):
            return None, {}, "dependency_not_ready"
        return None, {}, "candidate_unresolved"
    if classification.classification != "claimable" or classification.task is None:
        return None, {}, "candidate_unresolved"

    task = classification.task
    lane = ("cpu" if task.spec.is_cpu_only else "gpu") if is_quiescence_probe else request.parameters["lane"]
    admission_role = None if is_quiescence_probe else request.parameters["admission_role"]
    if (lane == "cpu") != task.spec.is_cpu_only:
        return None, {}, None
    if not task_machine_matches(task, cfg.machine_name):
        return None, {}, "placement_rejected"

    group_record: dict[str, Any] | None = None
    worker: dict[str, Any] | None = None
    group_revision: int | None = None
    group_dispatch_epoch: int | None = None
    group_worker_set_epoch: int | None = None
    worker_state_epoch: int | None = None
    worker_scheduling_role: str | None = None
    gpu_limit_gpus: int | None = None
    if task.group_name is not None:
        from ....runtime.group_namespace import read_group
        from ....runtime.records import normalize_group_record

        group_value = normalize_group_record(read_group(cfg.shared_root, task.group_name))
        group_record = group_value["group"]
        group_meta = group_value.get("meta")
        if not isinstance(group_meta, dict) or type(group_meta.get("revision")) is not int:
            return None, {}, "candidate_unresolved"
        group_revision = group_meta["revision"]
        group_dispatch_epoch = group_record.get("dispatch_epoch")
        group_worker_set_epoch = group_record.get("worker_set_epoch")
        if (
            request.operation_kind in {"idle_job_probe", "scheduling_readiness_publish"}
            and group_record.get("dispatch_state") == "paused"
        ):
            return None, {}, "locally_ineligible"
        if (
            group_record.get("dispatch_state") != "active"
            or type(group_dispatch_epoch) is not int
            or type(group_worker_set_epoch) is not int
        ):
            return None, {}, "candidate_unresolved"
        worker = group_record["worker_set"].get(cfg.machine_name)
        if worker is None or worker.get("state") != "active":
            return None, {}, "placement_rejected"
        worker_scheduling_role = worker.get("scheduling_role")
        if admission_role is None:
            admission_role = worker_scheduling_role
        if worker_scheduling_role != admission_role:
            return None, {}, "admission_role_mismatch"
        worker_state_epoch = worker.get("state_epoch", 0)
        gpu_limit_gpus = worker.get("gpu_limit_gpus")
        if type(worker_state_epoch) is not int or worker_state_epoch < 0:
            return None, {}, "candidate_unresolved"
        if gpu_limit_gpus is not None and type(gpu_limit_gpus) is not int:
            return None, {}, "candidate_unresolved"
        if lane == "gpu" and gpu_limit_gpus is not None and task.spec.requested_gpus > gpu_limit_gpus:
            return None, {}, "placement_rejected"
    elif admission_role is None:
        admission_role = "primary"
    elif admission_role != "primary":
        return None, {}, "admission_role_mismatch"

    task_revision = task.meta.get("revision")
    attempt_number = task.attempt_control.get("next_attempt_number")
    fencing_epoch = task.claim_control.get("fencing_epoch")
    if (
        type(task_revision) is not int
        or task_revision < 0
        or type(attempt_number) is not int
        or attempt_number <= 0
        or type(fencing_epoch) is not int
        or fencing_epoch < 0
    ):
        return None, {}, "candidate_unresolved"
    catalog_revision, partition_revision = _ready_reference_revisions(cfg, reference)
    requested_gpus = task.spec.requested_gpus if lane == "gpu" else 0
    requested_cpus = (task.spec.requested_cpus or 0) if lane == "cpu" else 0
    candidate = {
        "task_id": task.task_id,
        "task_revision": task_revision,
        "ready_identity": reference.identity,
        "ready_generation": reference.generation,
        "ready_scope": reference.queue_scope,
        "ready_revision": partition_revision,
        "catalog_revision": catalog_revision,
        "catalog_page": reference.catalog_page,
        "partition": reference.partition,
        "marker_name": reference.marker_name,
        "home_machine": reference.home_machine,
        "attempt_number": attempt_number,
        "attempt_id": f"{task.task_id}-attempt-{attempt_number}",
        "fencing_token": fencing_epoch + 1,
        "lane": lane,
        "requested_gpus": requested_gpus,
        "requested_cpus": requested_cpus,
        "admission_role": admission_role,
        "group_name": task.group_name,
        "group_revision": group_revision,
        "group_dispatch_epoch": group_dispatch_epoch,
        "group_worker_set_epoch": group_worker_set_epoch,
        "worker_state_epoch": worker_state_epoch,
        "worker_scheduling_role": worker_scheduling_role,
        "gpu_limit_gpus": gpu_limit_gpus,
    }
    revisions = {
        "task": task_revision,
        "ready_catalog": catalog_revision,
        "ready_partition": partition_revision,
    }
    if group_revision is not None:
        revisions["group"] = group_revision
    return candidate, revisions, None


def _scan_yield(scope, stage, cursor, revision, completed_routes, dependencies, budget) -> ScanYield:
    pending = dependencies.pending_position if stage == "dependency" else None
    task, task_revision, offset = pending or (None, None, 0)
    return ScanYield(
        scope=scope,
        stage=stage,
        catalog_page=(cursor.catalog_page or 0) if cursor else 0,
        partition=cursor.partition if cursor else None,
        after_name=cursor.after_name if cursor else None,
        source_revision=revision,
        completed_routes=completed_routes,
        dependency_task=task,
        dependency_revision=task_revision,
        dependency_offset=offset,
        elapsed_ms=budget.elapsed_ms,
        operations=budget.operations_used,
    )


def _probe_yield(session, key, stage, dependencies, budget):
    project, scope, lane = key
    route = session.route(key)
    cursor = route.recheck.cursor if route.recheck and route.recheck.is_active else route.cursor
    completed = sum(
        bit for name, bit in (("home", 1), ("shared", 2)) if session.route((project, name, lane)).is_complete
    )
    return _scan_yield(scope, stage, cursor, route.revision, completed, dependencies, budget)


_DEFAULT_SLICE_BUDGET = SliceBudget


def _probe_slice_budget() -> SliceBudget:
    """Create a bounded probe slice budget, preserving test monkeypatches of SliceBudget."""
    if SliceBudget is _DEFAULT_SLICE_BUDGET:
        return SliceBudget(policy=probe_work_budget_policy())
    return SliceBudget()


def _scheduler_quiescence_probe(
    request: ProjectIORequest, runtime_root: Path, *, probe_state: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Prove complete ready-route absence independently of dispatch positions."""
    from ....runtime.project_format import is_ranked_queue_project, validate_project_format
    from ....scheduling.ranked_dispatch import probe_ranked_quiescence

    budget = _probe_slice_budget()
    cfg = load_root_config(Path(request.canonical_shared_root), request.parameters["machine_name"])
    validate_project_format(cfg)
    if is_ranked_queue_project(cfg):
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
    # The codec's lane label only namespaces local continuation keys here. Both
    # resource lanes and roles are classified from exact Task/Group truth.
    if probe_state is None:
        probe_state = request.parameters["probe_state"]
    session = decode_probe_session(probe_state, request.project_id, cfg.machine_name, "gpu")
    keys = [(request.project_id, scope, "gpu") for scope in ("home", "shared")]
    session.begin_round("gpu", keys)
    is_idle_job_probe = request.operation_kind == "idle_job_probe"
    gpu_capacity = request.parameters.get("gpu_capacity") if is_idle_job_probe else None
    cpu_capacity = request.parameters.get("cpu_capacity") if is_idle_job_probe else None

    scan_dependencies = _dependency_scan(request, cfg, runtime_root, budget)

    def result(state: str) -> dict[str, Any]:
        return {"state": state, "probe_state": encode_probe_session(session, request.project_id, "gpu")}

    def exhausted(key, stage):
        return {**result("pending"), "_scan_yield": _probe_yield(session, key, stage, scan_dependencies, budget)}

    if ready_state.read_ready_index_status(cfg).get("state") != "active" or not is_group_ready_member_projection_usable(
        cfg
    ):
        return result("pending")
    has_scanned_route = False
    try:
        for key in keys:
            scope = key[1]
            if has_scanned_route and not session.route(key).is_complete and not budget.can_start_operation():
                return exhausted(key, "traversal")
            revision = ready_routes.ready_index_route_revision(cfg, scope, budget, check_deadline=False)
            previous = session.route(key)
            if previous.revision is not None and previous.revision != revision:
                # Primary probes recheck completed baselines. Retirement must
                # also restart an unfinished census when its prefix changes.
                session.invalidate_routes([key])
            decision = session.begin_route(key, revision)
            if not decision.should_scan:
                continue
            cursor = session.route(key).cursor
            has_scanned_route = True
            first_step = True
            while True:
                if not budget.can_start_operation(check_deadline=not first_step):
                    return exhausted(key, "traversal")
                first_step = False
                before = cursor
                peek = peek_ready_marker(cfg, request.project_id, scope, cursor, budget, read_only=True, resumable=True)
                if peek.exhausted or peek.unresolved:
                    session.record_progress(key, peek.cursor if peek.exhausted else before)
                    return exhausted(key, "traversal") if peek.exhausted else result("pending")
                cursor = peek.cursor
                if peek.reference is None:
                    session.record_progress(key, cursor)
                    # All completed routes are revalidated together before quiescence.
                    # Persist completion even if that final read needs a fresh slice.
                    session.finish_route(key, revision)
                    break
                before = peek.resume_before or before
                if not budget.can_start_record(check_deadline=False):
                    session.record_progress(key, before)
                    return exhausted(key, "classification")
                budget.consume_record()
                candidate, _revisions, reason = _scheduler_candidate(
                    request, cfg, peek.reference, cursor, scan_dependencies=scan_dependencies, is_quiescence_probe=True
                )
                if candidate is not None:
                    if is_idle_job_probe and (
                        candidate["requested_gpus"] > gpu_capacity or candidate["requested_cpus"] > cpu_capacity
                    ):
                        # The task is valid demand but cannot run under this
                        # capacity snapshot. Continue the census so a larger
                        # eligible task does not get hidden behind it.
                        session.record_progress(key, cursor)
                        continue
                    session.record_progress(key, before)
                    return result("active")
                if reason == "dependency_pending":
                    session.record_progress(key, before)
                    return exhausted(key, "dependency")
                if request.operation_kind == "scheduling_readiness_publish" and reason not in {
                    "candidate_unresolved",
                    "dependency_not_ready",
                }:
                    # A conclusive scheduler decision verifies the intake path even when this
                    # task cannot run. Readiness does not need a census of all queued tasks.
                    return result("active")
                if reason in {"candidate_unresolved", "dependency_not_ready"}:
                    session.record_progress(key, before)
                    return result("pending")
                session.record_progress(key, cursor)
        completed = session.completed_revisions("gpu", keys)
        if completed is None:
            return result("pending")
        for key, revision in completed.items():
            current = ready_routes.ready_index_route_revision(cfg, key[1], budget, check_deadline=False)
            if current != revision:
                session.invalidate_routes([key])
                return result("pending")
    except ready_routes.ReadyProbeBudgetExhausted:
        return exhausted(key, "verification")
    return result("quiescent")


def _scheduler_primary_probe(request: ProjectIORequest, runtime_root: Path) -> dict[str, Any]:
    """Scan primary truth independently of dispatch cursors."""
    from ....runtime.project_format import is_ranked_queue_project, validate_project_format
    from ....scheduling.ranked_dispatch import probe_ranked_primary_demand
    from ...primary_demand import probe_primary_demand

    parameters = request.parameters
    budget = _probe_slice_budget()
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    validate_project_format(cfg)
    if is_ranked_queue_project(cfg):
        from ....scheduling.ranked_dispatch import _is_initial_empty_legacy_probe_state

        lane = parameters["lane"]
        ranked_probe_state = parameters.get("probe_state")
        if isinstance(ranked_probe_state, Mapping) and _is_initial_empty_legacy_probe_state(ranked_probe_state):
            ranked_probe_state = None
        visible_cap = (
            int(parameters["visible_capacity"])
            if "visible_capacity" in parameters
            else (
                len(parameters.get("visible_gpu_ids", []))
                if lane == "gpu"
                else int(parameters.get("visible_cpu_slots", 0))
            )
        )
        free_cap = (
            int(parameters["free_capacity"])
            if "free_capacity" in parameters
            else (
                len(parameters.get("free_gpu_ids", [])) if lane == "gpu" else int(parameters.get("free_cpu_slots", 0))
            )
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
            "route_revisions": None,
            **(
                {"emptiness_witness": ranked_res["emptiness_witness"]}
                if ranked_res["emptiness_witness"] is not None
                else {}
            ),
        }
    project_id, lane = request.project_id, parameters["lane"]
    session = decode_probe_session(parameters["probe_state"], project_id, parameters["machine_name"], lane)
    keys = [(project_id, scope, lane) for scope in ("shared", "home")]
    demand = "unresolved"
    revisions = None
    sample = None
    dependencies = _dependency_scan(request, cfg, runtime_root, budget)
    if parameters["phase"] != "verify" or session.completed_revisions(lane, keys) is not None:
        probe = probe_primary_demand(
            session,
            {project_id},
            {project_id: cfg},
            {project_id: cfg},
            list(range(parameters["visible_capacity"])),
            list(range(parameters["free_capacity"])),
            budget,
            lane=lane,
            group_gpu_usage=parameters["group_gpu_usage"],
            scan_dependencies=dependencies,
        )
        demand = probe.state
        if probe.diagnostics and probe.diagnostics[-1].get("reason") == "probe_budget_exhausted":
            detail = probe.diagnostics[-1]
            sample = _probe_yield(
                session,
                (project_id, detail["route_scope"], lane),
                detail.get("stage", "traversal"),
                dependencies,
                budget,
            )
    if demand == "no_primary_demand":
        completed = session.completed_revisions(lane, keys)
        if completed is None:
            demand = "unresolved"
        else:
            revisions = {key[1]: revision for key, revision in completed.items()}
            try:
                for key, revision in completed.items():
                    observed = ready_routes.ready_index_route_revision(
                        cfg, key[1], budget, primary_only=True, lane=lane, check_deadline=False
                    )
                    if observed != revision:
                        session.invalidate_routes([key])
                        demand = "unresolved"
            except ready_routes.ReadyProbeBudgetExhausted:
                sample = _probe_yield(session, key, "verification", dependencies, budget)
                demand = "unresolved"
            if demand != "no_primary_demand":
                revisions = None
    emptiness_witness: dict[str, Any] | None = None
    if demand == "no_primary_demand" and revisions is not None:
        from ....runtime.availability.offer_deadlines import earliest_active_offer_deadline
        from ....runtime.project_activation import read_project_activation

        activation_epoch: str | None = None
        activation_sequence: int | None = None
        try:
            checkpoint = read_project_activation(cfg.shared_root)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            checkpoint = None
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get("project_activation"), dict):
            activation_epoch = checkpoint["project_activation"].get("epoch")
            activation_sequence = checkpoint["project_activation"].get("sequence")
        base_witness = session.aggregated_witness(keys)
        emptiness_witness = {
            "activation_epoch": activation_epoch,
            "activation_sequence": activation_sequence,
            "primary_lane_revisions": dict(revisions),
            "min_aggregation_needed": base_witness.get("min_aggregation_needed"),
            "min_exceeded_visible_needed": base_witness.get("min_exceeded_visible_needed"),
            "limit_blocked_group_usage": dict(base_witness.get("limit_blocked_group_usage") or {}),
            "earliest_offer_deadline_utc": earliest_active_offer_deadline(cfg),
        }
    return {
        **({"_scan_yield": sample} if sample is not None else {}),
        "demand": demand,
        "probe_state": encode_probe_session(session, project_id, lane),
        "route_revisions": revisions,
        **({"emptiness_witness": emptiness_witness} if emptiness_witness is not None else {}),
    }


def _scheduler_verify_primary_emptiness(request: ProjectIORequest) -> dict[str, Any]:
    """Verify durable activation + primary_lane_revisions + projection health across P Projects in one RPC."""
    from ....runtime.project_activation import read_project_activation
    from ....runtime.project_format import is_ranked_queue_project, validate_project_format
    from ....runtime.project_format import project_id as compute_project_id
    from ....runtime.ready import read_ready_index_state
    from ....runtime.ready.group_members import is_group_ready_member_projection_usable
    from ....scheduling.ranked_dispatch import verify_ranked_primary_emptiness

    lane = request.parameters["lane"]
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
            if is_ranked_queue_project(cfg):
                if verify_ranked_primary_emptiness(cfg, target, budget=budget):
                    verified.append(project_id)
                else:
                    stale.append(project_id)
                continue
            if target.get("scheduling_model", "cursor_v1") != "cursor_v1":
                stale.append(project_id)
                continue
            if not budget.can_start_operation():
                stale.append(project_id)
                continue
            budget.consume_operation()
            if read_ready_index_state(cfg) != "active" or not is_group_ready_member_projection_usable(cfg):
                stale.append(project_id)
                continue
            if not budget.can_start_operation():
                stale.append(project_id)
                continue
            budget.consume_operation()
            checkpoint = read_project_activation(cfg.shared_root)
            observed_epoch = None
            observed_sequence = None
            if isinstance(checkpoint, dict) and isinstance(checkpoint.get("project_activation"), dict):
                observed_epoch = checkpoint["project_activation"].get("epoch")
                observed_sequence = checkpoint["project_activation"].get("sequence")
            if observed_epoch != target["activation_epoch"] or observed_sequence != target["activation_sequence"]:
                stale.append(project_id)
                continue
            shared_rev = ready_routes.ready_index_route_revision(
                cfg, "shared", budget, primary_only=True, lane=lane, check_deadline=False
            )
            home_rev = ready_routes.ready_index_route_revision(
                cfg, "home", budget, primary_only=True, lane=lane, check_deadline=False
            )
            if shared_rev != target["shared_revision"] or home_rev != target["home_revision"]:
                stale.append(project_id)
                continue
            verified.append(project_id)
        except (ready_routes.ReadyProbeBudgetExhausted, OSError, RuntimeError, ValueError, KeyError, TypeError):
            stale.append(project_id)
    return {"verified_project_ids": verified, "stale_project_ids": stale}


def _scheduler_observe(request: ProjectIORequest, runtime_root: Path) -> dict[str, Any]:
    """Observe one bounded candidate slice without changing Project data."""
    from ....runtime.project_format import is_ranked_queue_project, validate_project_format
    from ....runtime.ready_v3 import RankedContinuation
    from ....scheduling.ranked_dispatch import observe_ranked_candidate

    machine_name = request.parameters["machine_name"]
    budget = SliceBudget()
    cfg = load_root_config(Path(request.canonical_shared_root), machine_name)
    validate_project_format(cfg)
    if is_ranked_queue_project(cfg):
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
    status = ready_state.read_ready_index_status(cfg)
    state_revision = status.get("revision")
    if type(state_revision) is not int or state_revision < 0:
        raise ValueError("ready index revision is invalid.")
    observed: dict[str, ReadyCursor] = {}
    next_positions: dict[str, ReadyCursor] = {}
    cursor_namespace = request.parameters["cursor_namespace"]
    for scope in ("home", "shared"):
        cursor = load_ready_cursor(cfg, cursor_namespace, scope)
        observed[scope] = cursor
        next_positions[scope] = cursor

    def evidence(
        outcome: str, reason: str, candidate: dict[str, Any] | None, revisions: dict[str, int]
    ) -> dict[str, Any]:
        return {
            "outcome": outcome,
            "reason": reason,
            "source_revisions": {"ready_index": state_revision, **revisions},
            "candidate": candidate,
            "cursor": {
                "namespace": cursor_namespace,
                "routes": {
                    scope: {
                        "observed": _cursor_position(observed[scope]),
                        "next": _cursor_position(next_positions[scope]),
                    }
                    for scope in ("home", "shared")
                },
            },
        }

    if status.get("state") != "active":
        return evidence("none", "ready_index_inactive", None, {})

    scan_dependencies = _dependency_scan(request, cfg, runtime_root, budget)
    home_end = None

    def exhausted(scope, stage):
        # If home wrapped using the last hard allowance, resume at its tail
        # until shared receives a step. Replaying the full home route can starve shared.
        if scope == "shared" and home_end is not None and next_positions[scope] == observed[scope]:
            next_positions["home"] = home_end
        result = evidence("none", "slice_exhausted", None, {})
        result["_scan_yield"] = _scan_yield(
            scope, stage, next_positions[scope], route_revision, int(scope == "shared"), scan_dependencies, budget
        )
        return result

    encountered: set[str] = set()
    for scope in ("home", "shared"):
        try:
            route_revision = ready_routes.ready_index_route_revision(cfg, scope, budget, check_deadline=False)
        except ready_routes.ReadyProbeBudgetExhausted:
            route_revision = None
            return exhausted(scope, "verification")
        except (OSError, KeyError, TypeError, ValueError):
            # The watermark identifies repeated stalls. Dispatch still validates
            # the candidate and its source revisions at claim time.
            route_revision = None
        cursor = next_positions[scope]
        first_step = True
        while True:
            if not budget.can_start_operation(check_deadline=not first_step):
                return exhausted(scope, "traversal")
            first_step = False
            peek = peek_ready_marker(cfg, cursor_namespace, scope, cursor, budget, read_only=True, resumable=True)
            before = peek.resume_before or cursor
            cursor = peek.cursor
            next_positions[scope] = cursor
            if peek.exhausted:
                return exhausted(scope, "traversal")
            if peek.unresolved:
                return evidence("none", "candidate_unresolved", None, {})
            if peek.reference is None:
                if scope == "home":
                    home_end = before
                break
            if not budget.can_start_record(check_deadline=False):
                next_positions[scope] = before
                return exhausted(scope, "classification")
            budget.consume_record()
            candidate, revisions, skip_reason = _scheduler_candidate(
                request, cfg, peek.reference, cursor, scan_dependencies=scan_dependencies
            )
            if skip_reason == "dependency_pending":
                next_positions[scope] = before
                return exhausted(scope, "dependency")
            if skip_reason == "candidate_unresolved":
                return evidence("none", "candidate_unresolved", None, {})
            if skip_reason is not None:
                encountered.add(skip_reason)
                continue
            if candidate is None:
                continue
            return evidence("candidate", "candidate_ready", candidate, revisions)

    for reason in ("dependency_not_ready", "placement_rejected", "admission_role_mismatch"):
        if reason in encountered:
            return evidence("none", reason, None, {})
    return evidence("none", "no_candidate", None, {})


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
