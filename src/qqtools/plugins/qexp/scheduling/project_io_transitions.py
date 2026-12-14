"""Isolated Project-I/O scheduling and authority transitions (zero local reservation I/O)."""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..domain.attempt_invariants import (
    PROCESS_IDENTITY_FIELDS,
    attempt_matches_identity,
    bounded_lease_is_current,
    claim_matches_attempt_identity,
    has_termination_request,
    has_valid_authority_mode,
    is_cleanup_pending_on_task,
    is_terminal_task_attempt_pair,
    offer_matches_claim_candidate,
    process_identity_fields_match,
    valid_utc_timestamp,
    validate_launch_claim_identity,
)
from ..domain.policies import group_allows, task_machine_matches
from ..infrastructure.clock import clock_evidence as _clock_evidence
from ..infrastructure.clock import parse_utc
from ..launch_policy import validate_launch_handoff_timeout_seconds
from ..layout import load_machine_registration
from ..runtime.attempt_logs import claim_log_admission, log_admission_status
from ..runtime.attempt_recovery import recover_orphaned_attempt_shared
from ..runtime.authority_lock import authority_locks
from ..runtime.claims import archive_claim
from ..runtime.dependencies import dependency_gate
from ..runtime.durable_ownership import OwnershipTransitionConflict, transition_attempt_ownership
from ..runtime.gather import GatherSlotRecord, read_gather_slot
from ..runtime.gather_policy import evaluate_gather_competitor_admission, evaluate_gather_policy
from ..runtime.group_cancellation import has_active_cancellation
from ..runtime.group_discovery.changes import record_task_change
from ..runtime.group_namespace import read_group
from ..runtime.lease import clock_capability, load_lease_policy, persist_clock_observation
from ..runtime.operation_store import operation_exists
from ..runtime.paths import attempt_path, shared_paths, task_path
from ..runtime.queue_contracts import MachineView
from ..runtime.records import AttemptRecord, TaskRecord, normalize_group_record, utc_now
from ..runtime.registration_protocol import validate_registration
from ..runtime.scheduling_mutations import clear_gather_overlay
from ..runtime.store import atomic_replace, read_json
from ..runtime.submission_control import SubmissionControlUnavailable, read_submission_state
from ..runtime.tasks import load_task, save_task

_GATHER_SNAPSHOT_MAX_AGE_SECONDS = 300.0
_GATHER_SNAPSHOT_FUTURE_SKEW_SECONDS = 5.0
_MAX_GATHER_LOCK_RETRIES = 4


def _read_gather_slot_safe(root: Path, machine: str) -> tuple[GatherSlotRecord | None, bool]:
    """Return ``(slot, readable)`` without raising on corrupt or missing slots."""
    try:
        return read_gather_slot(root, machine), True
    except (OSError, ValueError, TypeError):
        return None, False


def _load_task_authority(cfg: RootConfig, task_id: str) -> tuple[TaskRecord | None, bool]:
    """Return ``(task, readable)`` distinguishing verified absence from read/parse errors."""
    try:
        return load_task(cfg, task_id), True
    except FileNotFoundError:
        return None, True
    except (OSError, KeyError, ValueError, TypeError):
        return None, False


def _parse_fresh_utc(value: object, *, now: datetime) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = parse_utc(value)
    except (TypeError, ValueError, OverflowError):
        return False
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return False
    age = (now - parsed.astimezone(timezone.utc)).total_seconds()
    return -_GATHER_SNAPSHOT_FUTURE_SKEW_SECONDS <= age <= _GATHER_SNAPSHOT_MAX_AGE_SECONDS


def _valid_gpu_id_list(value: object) -> tuple[int, ...] | None:
    if not isinstance(value, list) or any(type(gid) is not int or gid < 0 for gid in value):
        return None
    return tuple(sorted(set(value)))


def _build_claim_gather_machine_view(
    cfg: RootConfig,
    *,
    project_id: str,
    gather_group_name: str | None,
    competitor_task_id: str,
    offer: Mapping[str, Any],
    now: datetime,
) -> tuple[MachineView, int]:
    """Build a conservative MachineView from shared ``gpu.json`` and ``summary.json`` snapshots."""
    state_dir = shared_paths(cfg.shared_root)["machines"] / cfg.machine_name / "state"
    unresolved = MachineView(
        machine_name=cfg.machine_name,
        is_stale=True,
        capacity_known=False,
        group_usage_known=False,
    )
    try:
        gpu_doc = read_json(state_dir / "gpu.json")
        summary_doc = read_json(state_dir / "summary.json")
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return unresolved, 0

    if not isinstance(gpu_doc, Mapping) or not isinstance(gpu_doc.get("gpu"), Mapping):
        return unresolved, 0
    if not isinstance(summary_doc, Mapping) or not isinstance(summary_doc.get("summary"), Mapping):
        return unresolved, 0

    gpu_sec = gpu_doc["gpu"]
    summary_sec = summary_doc["summary"]
    if not _parse_fresh_utc(gpu_sec.get("observed_at"), now=now) or not _parse_fresh_utc(
        summary_sec.get("observed_at"), now=now
    ):
        return unresolved, 0

    gpu_sig = gpu_sec.get("occupancy_signature")
    sum_sig = summary_sec.get("occupancy_signature")
    if isinstance(gpu_sig, str) and isinstance(sum_sig, str) and gpu_sig != sum_sig:
        return unresolved, 0

    if gpu_sec.get("capacity_known") is False:
        return unresolved, 0

    gpu_policy = gpu_sec.get("gpu_policy")
    if isinstance(gpu_policy, Mapping):
        visible_status = gpu_policy.get("visible_status")
        if visible_status is not None and visible_status not in {"available", "empty"}:
            return unresolved, 0
        discovery_status = gpu_policy.get("discovery_status")
        if discovery_status in {"invalid", "unavailable"}:
            return unresolved, 0

    raw_visible = gpu_sec.get("visible_gpus")
    if raw_visible is None:
        raw_visible = gpu_sec.get("visible_gpu_ids")
    if raw_visible is None and isinstance(gpu_policy, Mapping):
        raw_visible = gpu_policy.get("visible_gpu_ids")
    visible_gpus = _valid_gpu_id_list(raw_visible)
    if visible_gpus is None:
        return unresolved, 0

    raw_draining = gpu_sec.get("draining_gpus")
    if raw_draining is None:
        raw_draining = gpu_sec.get("draining_gpu_ids")
    if raw_draining is None and isinstance(gpu_policy, Mapping):
        raw_draining = gpu_policy.get("draining_gpu_ids")
    draining_gpus = _valid_gpu_id_list([] if raw_draining is None else raw_draining)
    if draining_gpus is None:
        return unresolved, 0

    raw_reserved = gpu_sec.get("reserved_gpu_ids")
    reserved_gpus = _valid_gpu_id_list([] if raw_reserved is None else raw_reserved)
    if reserved_gpus is None:
        return unresolved, 0

    raw_busy = gpu_sec.get("external_busy_gpus")
    external_busy_gpus = _valid_gpu_id_list([] if raw_busy is None else raw_busy)
    if external_busy_gpus is None:
        return unresolved, 0

    raw_ext_policy = gpu_sec.get("external_vram_policy")
    external_vram_policy = raw_ext_policy if isinstance(raw_ext_policy, str) else None

    reservations = summary_sec.get("machine_reservations")
    if not isinstance(reservations, list):
        return unresolved, 0

    offer_res_id = offer.get("reservation_id")
    offer_gpus = len(offer.get("gpu_ids") or ())
    offer_deducted = any(
        isinstance(item, Mapping)
        and item.get("reservation_id") == offer_res_id
        and item.get("state") in {"provisional", "active"}
        for item in reservations
    )

    group_gpu_usage = 0
    if gather_group_name is not None:
        for item in reservations:
            if (
                isinstance(item, Mapping)
                and item.get("project_id") == project_id
                and item.get("group_name") == gather_group_name
                and item.get("state") in {"provisional", "active"}
                and not (offer_deducted and item.get("reservation_id") == offer_res_id)
            ):
                res_gpus = item.get("gpu_ids")
                if isinstance(res_gpus, list):
                    group_gpu_usage += len(res_gpus)

    effective_busy = set(external_busy_gpus) if external_vram_policy in (None, "skip-busy") else set()
    unreserved_gpu_capacity = len(set(visible_gpus) - set(draining_gpus) - set(reserved_gpus) - effective_busy)

    return (
        MachineView(
            machine_name=cfg.machine_name,
            visible_gpus=visible_gpus,
            draining_gpus=draining_gpus,
            external_busy_gpus=external_busy_gpus,
            reserved_gpus=reserved_gpus,
            unreserved_gpu_capacity=unreserved_gpu_capacity,
            provisional_offer_deducted=offer_deducted,
            external_vram_policy=external_vram_policy,
            capacity_known=True,
            group_usage_known=True,
            provisional_offer_gpus=offer_gpus if offer_deducted else 0,
            provisional_offer_task_id=competitor_task_id if offer_deducted else None,
        ),
        group_gpu_usage,
    )


def _evaluate_active_gather_competitor_barrier(
    cfg: RootConfig,
    *,
    gather_target: TaskRecord,
    competitor_task: TaskRecord,
    offer: Mapping[str, Any],
    project_id: str,
    provided_machine_view: MachineView | None = None,
) -> str | None:
    """Return a ``no_claim`` reason if an active Gather barrier blocks ``competitor_task``."""
    target_structurally_infeasible = False
    group_gpu_limit: int | None = None

    if (
        gather_target.spec.lane != "gpu"
        or int(gather_target.spec.requested_gpus or 0) < 1
        or gather_target.is_paused
        or not is_task_claim_eligible(cfg, gather_target)
        or not dependency_gate(cfg, gather_target).is_ready
    ):
        target_structurally_infeasible = True
    elif gather_target.group_name is not None:
        try:
            t_group_doc = normalize_group_record(read_group(cfg.shared_root, gather_target.group_name))
        except FileNotFoundError:
            target_structurally_infeasible = True
        else:
            t_group = t_group_doc["group"]
            t_worker = t_group["worker_set"].get(cfg.machine_name)
            if (
                has_active_cancellation(cfg, gather_target, t_group_doc)
                or t_group.get("dispatch_state") != "active"
                or t_worker is None
                or t_worker.get("state") != "active"
                or t_worker.get("scheduling_role") == "borrow"
            ):
                target_structurally_infeasible = True
            else:
                group_gpu_limit = t_worker.get("gpu_limit_gpus")

    if provided_machine_view is not None:
        machine_view = provided_machine_view
        group_gpu_usage = (
            int(machine_view.group_gpu_usage.get(gather_target.group_name, 0))
            if gather_target.group_name is not None
            else 0
        )
    else:
        machine_view, group_gpu_usage = _build_claim_gather_machine_view(
            cfg,
            project_id=project_id,
            gather_group_name=gather_target.group_name,
            competitor_task_id=competitor_task.task_id,
            offer=offer,
            now=datetime.now(timezone.utc),
        )

    decision = evaluate_gather_policy(
        machine_view,
        requested_gpus=max(1, int(gather_target.spec.requested_gpus or 1)),
        group_gpu_usage=group_gpu_usage,
        group_gpu_limit=group_gpu_limit,
        target_task_id=gather_target.task_id,
        target_structurally_infeasible=target_structurally_infeasible,
        authority_known=True,
    )
    competitor = evaluate_gather_competitor_admission(
        decision,
        competitor_gpus=int(competitor_task.spec.requested_gpus or 0),
        same_group=(competitor_task.group_name is not None and competitor_task.group_name == gather_target.group_name),
        machine_view=machine_view,
        competitor_task_id=competitor_task.task_id,
    )
    if competitor.allowed:
        return None
    if competitor.reason in {"held_by_gather", "gather_unresolved"}:
        return competitor.reason
    return "held_by_gather"


def is_task_claim_eligible(cfg: RootConfig, task: TaskRecord) -> bool:
    """Return whether *task* is currently eligible to be claimed on *cfg.machine_name*."""
    if task.state["projection"] != "queued" or task.claim_control.get("active_claim"):
        return False
    if is_cleanup_pending_on_task(task):
        return False
    if operation_exists(cfg, "cleanup", task.task_id):
        return False
    if task.control.get("cancellation_requested_at"):
        return False
    operation_id = task.submission_operation_id
    if not operation_id:
        return False
    try:
        submission_state = read_submission_state(cfg, operation_id)
    except (FileNotFoundError, SubmissionControlUnavailable):
        return False
    if submission_state != "committed":
        return False
    if not task.group_name:
        return task_machine_matches(task, cfg.machine_name)
    try:
        group = read_group(cfg.shared_root, task.group_name)
        if has_active_cancellation(cfg, task, group):
            return False
        return group_allows(group, task, cfg.machine_name)
    except FileNotFoundError:
        return False


def _registration_is_current(record: object, project_id: str, cfg: RootConfig) -> bool:
    if not isinstance(record, dict) or record.get("state") != "eligible":
        return False
    try:
        validate_registration(record, project_id, cfg)
        expires_at = datetime.fromisoformat(record["eligibility_expires_at"].replace("Z", "+00:00"))
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return False
    return expires_at > datetime.now(timezone.utc)


def _persist_starting_pair_locked(
    cfg: RootConfig,
    task: TaskRecord,
    attempt: AttemptRecord,
    *,
    launch_id: str,
    authorized_at: str,
    mutation_fence: Callable[[], None] | None = None,
    launch_handoff_timeout_seconds: int | float | None = None,
    task_writer: Callable[[TaskRecord], None] | None = None,
) -> None:
    if task_writer is None:
        task_writer = lambda value: save_task(cfg, value)

    def write_attempt(value: AttemptRecord) -> None:
        target = attempt_path(cfg.shared_root, value.task_id, value.attempt_number)
        if mutation_fence is None:
            atomic_replace(target, value.to_dict(), verify_inode=False)
        else:
            atomic_replace(
                target,
                value.to_dict(),
                before_replace=lambda _stat: mutation_fence(),
                verify_inode=False,
            )

    result = transition_attempt_ownership(
        cfg,
        task,
        attempt,
        target_phase="starting",
        launch_id=launch_id,
        authorized_at=authorized_at,
        launch_handoff_timeout_seconds=launch_handoff_timeout_seconds,
        mutation_fence=mutation_fence,
        task_writer=task_writer,
        attempt_writer=write_attempt,
    )
    # Replay repair returns a projected copy because its Task is already
    # durable. Keep the caller's Attempt object equally current.
    for field in (
        "phase",
        "lease",
        "authority_mode",
        "authorization",
        "timestamps",
    ):
        setattr(attempt, field, copy.deepcopy(getattr(result.attempt, field)))


def committed_claim_evidence_locked(
    cfg: object,
    candidate: Mapping[str, Any],
    offer: Mapping[str, Any],
    task: TaskRecord,
) -> dict[str, Any] | None:
    """Recover only an exact claim that still owns current execution authority under authority_locks."""
    claim = task.claim_control.get("active_claim") or {}
    owns_current_authority = (
        claim.get("attempt_id") == candidate["attempt_id"]
        and claim.get("attempt_number") == candidate["attempt_number"]
        and claim.get("reservation_id") == offer["reservation_id"]
        and claim.get("fencing_token") == candidate["fencing_token"]
        and task.attempt_control.get("current_attempt_id") == candidate["attempt_id"]
        and task.attempt_control.get("current_attempt_number") == candidate["attempt_number"]
    )
    if not owns_current_authority:
        return None
    if claim.get("machine_name") != cfg.machine_name:
        raise RuntimeError("matching shared claim belongs to another machine")

    path = attempt_path(cfg.shared_root, candidate["task_id"], candidate["attempt_number"])
    try:
        attempt = read_json(path)["attempt"]
    except FileNotFoundError as exc:
        raise RuntimeError("matching shared claim is not yet durably materialized") from exc
    if not isinstance(attempt, dict):
        raise RuntimeError("matching shared claim has invalid attempt evidence")
    gpu_ids = list(offer["gpu_ids"])
    exact_attempt = (
        attempt.get("machine_name") == cfg.machine_name
        and attempt.get("attempt_id") == candidate["attempt_id"]
        and attempt.get("task_id") == candidate["task_id"]
        and attempt.get("attempt_number") == candidate["attempt_number"]
        and attempt.get("reservation_id") == offer["reservation_id"]
        and attempt.get("current_fencing_token") == candidate["fencing_token"]
        and attempt.get("assigned_gpus") == gpu_ids
    )
    if not exact_attempt:
        raise RuntimeError("matching shared claim has inconsistent attempt evidence")
    if attempt.get("phase") not in {"claimed", "starting", "running"}:
        raise RuntimeError("matching shared claim is awaiting authority reconciliation")
    return {
        "outcome": "claimed",
        "attempt_id": candidate["attempt_id"],
        "attempt_number": candidate["attempt_number"],
        "fencing_token": candidate["fencing_token"],
        "reservation_id": offer["reservation_id"],
        "gpu_ids": gpu_ids,
        "cpu_slots": offer["cpu_slots"],
    }


def claim_project_io_candidate(
    cfg: RootConfig,
    candidate: dict[str, Any],
    offer: dict[str, Any],
    *,
    project_id: str,
    registration_generation: str,
    admission_role: str,
    source_revisions: dict[str, int],
    mutation_fence: Callable[[], None],
    initial_task: TaskRecord | None = None,
    checked_under_lock: bool = False,
    machine_view: MachineView | None = None,
) -> dict[str, Any]:
    """Commit one observed candidate using its already-owned local resource offer.

    This path writes only Project Task and Attempt truth.  In particular, it
    never consults or changes either machine-local reservation backend.
    """
    no_claim = lambda reason: {"outcome": "no_claim", "reason": reason}
    task_id = candidate.get("task_id")

    def pre_lock_no_claim(reason: str) -> dict[str, Any]:
        if not checked_under_lock and isinstance(task_id, str) and task_id:
            try:
                probe_task = initial_task if initial_task is not None else load_task(cfg, task_id)
            except (FileNotFoundError, KeyError, ValueError):
                probe_task = None
            if probe_task is not None and probe_task.task_id == task_id:
                with authority_locks(cfg, probe_task):
                    try:
                        locked_task = load_task(cfg, task_id)
                    except (FileNotFoundError, KeyError, ValueError):
                        locked_task = None
                    if locked_task is not None:
                        committed = committed_claim_evidence_locked(cfg, candidate, offer, locked_task)
                        if committed is not None:
                            return committed
        return no_claim(reason)

    if not isinstance(task_id, str) or not task_id:
        return no_claim("offer_mismatch")
    if admission_role not in {"primary", "borrow"}:
        return pre_lock_no_claim("admission_role_changed")
    if candidate.get("admission_role") != admission_role or (
        candidate.get("group_name") is not None and offer.get("worker_scheduling_role") != admission_role
    ):
        return pre_lock_no_claim("admission_role_changed")
    if admission_role == "borrow" and (candidate.get("group_name") is None or offer.get("group_name") is None):
        return pre_lock_no_claim("admission_role_changed")

    from ..runtime.project_format import validate_project_format

    validate_project_format(cfg)
    if candidate.get("scheduling_model") != "ranked_queue_v1":
        return pre_lock_no_claim("scheduling_model_mismatch")
    del source_revisions
    if not offer_matches_claim_candidate(
        candidate,
        offer,
        project_id=project_id,
        shared_root=str(cfg.shared_root),
        registration_generation=registration_generation,
        admission_role=admission_role,
    ):
        return pre_lock_no_claim("offer_mismatch")

    if log_admission_status(cfg.shared_root)["state"] != "ready":
        return pre_lock_no_claim("attempt_logs_unverified")
    policy = load_lease_policy(cfg)
    capability = clock_capability(cfg, policy)
    authority_mode = "bounded_lease" if capability.is_healthy else "holder_bound"
    clock_evidence = None
    if capability.observation:
        mutation_fence()
        persist_clock_observation(cfg, capability.observation)
        clock_evidence = _clock_evidence(capability.observation)

    initial = initial_task if initial_task is not None else load_task(cfg, task_id)
    if initial.group_name != candidate.get("group_name"):
        return pre_lock_no_claim("group_changed")
    is_gpu_claim = candidate.get("lane") == "gpu" or not initial.spec.is_cpu_only
    gather_machines = (cfg.machine_name,) if is_gpu_claim else ()
    max_attempts = _MAX_GATHER_LOCK_RETRIES if is_gpu_claim else 1

    for _lock_attempt in range(max_attempts):
        extra_task_ids: tuple[str, ...] = ()
        extra_group_names: tuple[str, ...] = ()
        if is_gpu_claim:
            pre_slot, _ = _read_gather_slot_safe(cfg.shared_root, cfg.machine_name)
            if pre_slot is not None and pre_slot.task_id != task_id:
                extra_task_ids = (pre_slot.task_id,)
                pre_target, _ = _load_task_authority(cfg, pre_slot.task_id)
                if pre_target is not None and pre_target.group_name is not None:
                    extra_group_names = (pre_target.group_name,)

        lock_kwargs: dict[str, tuple[str, ...]] = {}
        if extra_task_ids:
            lock_kwargs["extra_task_ids"] = extra_task_ids
        if extra_group_names:
            lock_kwargs["extra_group_names"] = extra_group_names
        if gather_machines:
            lock_kwargs["gather_machines"] = gather_machines

        with authority_locks(cfg, initial, **lock_kwargs):
            task = load_task(cfg, task_id)
            if not checked_under_lock:
                committed = committed_claim_evidence_locked(cfg, candidate, offer, task)
                if committed is not None:
                    return committed
            with claim_log_admission(cfg.shared_root) as ready:
                if not ready:
                    return no_claim("attempt_logs_unverified")
                registration_envelope = load_machine_registration(cfg) or {}
                registration = registration_envelope.get("registration")
                if (
                    not isinstance(registration, dict)
                    or registration.get("project_id") != project_id
                    or registration.get("shared_root") != str(cfg.shared_root)
                    or registration.get("machine_name") != cfg.machine_name
                    or registration.get("generation") != registration_generation
                    or not _registration_is_current(registration, project_id, cfg)
                ):
                    return no_claim("candidate_stale")
                fence_owner = getattr(mutation_fence, "__self__", None)
                if hasattr(fence_owner, "try_cache_registration") and hasattr(
                    fence_owner, "invalidate_registration_cache"
                ):
                    if authority_mode == "bounded_lease":
                        fence_owner.try_cache_registration(cfg, registration, require_eligible=True, policy=policy)
                    else:
                        fence_owner.invalidate_registration_cache()
                if task.group_name != initial.group_name:
                    return no_claim("group_changed")
                if task.meta.get("revision") != candidate.get("task_revision"):
                    return no_claim("task_changed")
                if task.ready_generation != candidate.get("ready_generation"):
                    return no_claim("ready_changed")
                if (
                    task.attempt_control.get("next_attempt_number") != candidate.get("attempt_number")
                    or task.claim_control.get("fencing_epoch", -1) + 1 != candidate.get("fencing_token")
                    or candidate.get("attempt_id") != f"{task_id}-attempt-{candidate.get('attempt_number')}"
                ):
                    return no_claim("task_changed")
                if (
                    (candidate.get("lane") == "cpu") != task.spec.is_cpu_only
                    or (candidate.get("lane") == "gpu" and task.spec.requested_gpus != candidate.get("requested_gpus"))
                    or (
                        candidate.get("lane") == "cpu"
                        and (task.spec.requested_cpus or 0) != candidate.get("requested_cpus")
                    )
                ):
                    return no_claim("task_changed")

                from ..runtime.execution_transitions import execute_claim_transition, raise_transition_error
                from ..runtime.mutation_contracts import TruthOutcome
                from ..runtime.placement import task_gather_blocks_machine
                from ..runtime.ready_v3 import (
                    bucket_address_for_task,
                    has_dirty_markers,
                    read_ready_v3_state,
                    task_is_ready_v3_indexable,
                    verify_ranked_bucket_membership,
                )

                # DEV-14: Non-target Gather rejection precedes generic is_task_claim_eligible()
                # so non-target peers reliably report 'gather_non_target' instead of 'candidate_stale'.
                if task_gather_blocks_machine(task, cfg.machine_name):
                    return no_claim("gather_non_target")
                if not is_task_claim_eligible(cfg, task):
                    return no_claim("candidate_stale")
                if not dependency_gate(cfg, task).is_ready:
                    return no_claim("dependency_not_ready")

                if candidate.get("scheduling_model") != "ranked_queue_v1":
                    return no_claim("scheduling_model_mismatch")

                pre_claim_bucket_key: str | None = None
                if not task.is_ranked_queue:
                    return no_claim("scheduling_model_mismatch")
                if task.is_paused:
                    return no_claim("candidate_stale")
                rv3_state = read_ready_v3_state(cfg)
                if rv3_state is None or rv3_state.get("state") != "active" or has_dirty_markers(cfg):
                    return no_claim("ready_changed")
                cand_kind = candidate.get("kind")
                if cand_kind == "ready_v3_bucket_entry":
                    # DEV-15: An actively gathered Task cannot be claimed via ordinary bucket evidence.
                    if task.gather_state is not None:
                        return no_claim("gather_changed")
                    if not task_is_ready_v3_indexable(task):
                        return no_claim("candidate_stale")
                    pre_claim_bucket_key = bucket_address_for_task(task).bucket_key
                    expected_bucket_key = candidate.get("bucket_key")
                    if expected_bucket_key is None or pre_claim_bucket_key != expected_bucket_key:
                        return no_claim("ready_changed")
                    if task.queue_rank != candidate.get("queue_rank") or task.ready_generation != candidate.get(
                        "ready_generation"
                    ):
                        return no_claim("ready_changed")
                    if not verify_ranked_bucket_membership(
                        cfg,
                        pre_claim_bucket_key,
                        task_id=task_id,
                        queue_rank=int(candidate["queue_rank"]),
                        ready_gen=int(candidate["ready_generation"]),
                    ):
                        return no_claim("ready_changed")
                elif cand_kind == "active_gather_target":
                    gather = task.gather_state
                    if (
                        not isinstance(gather, dict)
                        or gather.get("target_machine") != cfg.machine_name
                        or gather.get("gather_id") != candidate.get("gather_id")
                        or gather.get("generation") != candidate.get("gather_generation")
                    ):
                        return no_claim("gather_changed")
                    if task_is_ready_v3_indexable(task):
                        pre_claim_bucket_key = bucket_address_for_task(task).bucket_key
                else:
                    return no_claim("candidate_invalid")

                # PITCH-03 / PITCH-04: Revalidate active Gather slot under gather_slot_lock for GPU claims.
                if is_gpu_claim:
                    slot, slot_readable = _read_gather_slot_safe(cfg.shared_root, cfg.machine_name)
                    if not slot_readable:
                        return no_claim("gather_unresolved")
                    if slot is not None and slot.task_id != task_id:
                        if slot.task_id not in extra_task_ids:
                            continue
                        gather_target, target_readable = _load_task_authority(cfg, slot.task_id)
                        if not target_readable:
                            return no_claim("gather_unresolved")
                        if (
                            gather_target is not None
                            and slot.matches_overlay(gather_target.gather_state)
                            and gather_target.state.get("projection") == "queued"
                        ):
                            barrier_reason = _evaluate_active_gather_competitor_barrier(
                                cfg,
                                gather_target=gather_target,
                                competitor_task=task,
                                offer=offer,
                                project_id=project_id,
                                provided_machine_view=machine_view,
                            )
                            if barrier_reason is not None:
                                return no_claim(barrier_reason)

                group: dict[str, Any] | None = None
                worker: dict[str, Any] | None = None
                if task.group_name:
                    try:
                        group_value = normalize_group_record(read_group(cfg.shared_root, task.group_name))
                    except FileNotFoundError:
                        return no_claim("group_changed")
                    group = group_value["group"]
                    group_meta = group_value.get("meta")
                    worker = group["worker_set"].get(cfg.machine_name)
                    if (
                        not isinstance(group_meta, dict)
                        or group_meta.get("revision") != candidate.get("group_revision")
                        or group.get("dispatch_epoch") != candidate.get("group_dispatch_epoch")
                        or group.get("worker_set_epoch") != candidate.get("group_worker_set_epoch")
                    ):
                        return no_claim("group_changed")
                    if (
                        worker is None
                        or worker.get("state") != "active"
                        or worker.get("scheduling_role") != admission_role
                    ):
                        return no_claim("admission_role_changed")
                    if (
                        worker.get("state_epoch", 0) != candidate.get("worker_state_epoch")
                        or worker.get("scheduling_role") != candidate.get("worker_scheduling_role")
                        or worker.get("gpu_limit_gpus") != candidate.get("gpu_limit_gpus")
                    ):
                        return no_claim("group_changed")
                    if task.spec.is_cpu_only is False and worker.get("gpu_limit_gpus") is not None:
                        if task.spec.requested_gpus > worker["gpu_limit_gpus"]:
                            return no_claim("group_changed")
                elif admission_role != "primary" or candidate.get("admission_role") != "primary":
                    return no_claim("admission_role_changed")
                if not task_machine_matches(task, cfg.machine_name):
                    return no_claim("candidate_stale")
                if task.group_name and group is not None and has_active_cancellation(cfg, task, group_value):
                    return no_claim("candidate_stale")

                gpu_ids = list(offer["gpu_ids"])
                if (
                    task.spec.is_cpu_only and (gpu_ids or offer.get("cpu_slots") != (task.spec.requested_cpus or 0))
                ) or (
                    not task.spec.is_cpu_only
                    and (len(gpu_ids) != task.spec.requested_gpus or offer.get("cpu_slots") != 0)
                ):
                    return no_claim("offer_mismatch")
                attempt_number = candidate["attempt_number"]
                attempt_file = attempt_path(cfg.shared_root, task_id, attempt_number)
                if attempt_file.exists():
                    return no_claim("task_changed")
                token = candidate["fencing_token"]
                attempt = AttemptRecord.claimed(
                    task,
                    cfg.machine_name,
                    gpu_ids,
                    offer["reservation_id"],
                    token,
                    authority_mode=authority_mode,
                    clock_evidence=clock_evidence,
                    lease_seconds=policy.ttl_seconds,
                    attempt_id=candidate["attempt_id"],
                )
                claim = {
                    "claim_id": attempt.attempt_id,
                    "attempt_id": attempt.attempt_id,
                    "attempt_number": attempt_number,
                    "machine_name": cfg.machine_name,
                    "reservation_id": offer["reservation_id"],
                    "queue_origin": "ranked_v3",
                    "fencing_token": token,
                    "claimed_at": utc_now(),
                    "authority_mode": authority_mode,
                    "clock_error_bound_seconds": (clock_evidence or {}).get("clock_error_bound_seconds"),
                    "clock_provider": (clock_evidence or {}).get("provider"),
                    "clock_observation_id": (clock_evidence or {}).get("observation_id"),
                    "lease_expires_at": attempt.lease["expires_at"],
                    "launch_state": "claimed",
                    "launch_authorized_at": None,
                    "group_dispatch_epoch": None,
                    "group_worker_set_epoch": None,
                }
                if task.group_name and group is not None and worker is not None:
                    claim.update(
                        {
                            "group_dispatch_epoch": group["dispatch_epoch"],
                            "group_worker_set_epoch": group["worker_set_epoch"],
                            "worker_state_epoch": worker["state_epoch"],
                            "worker_scheduling_role": worker["scheduling_role"],
                            "gpu_limit_gpus": worker["gpu_limit_gpus"],
                            "admitted_as_borrow": admission_role == "borrow",
                        }
                    )
                    attempt.authorization.update(
                        {
                            "group_dispatch_epoch": group["dispatch_epoch"],
                            "group_worker_set_epoch": group["worker_set_epoch"],
                            "worker_state_epoch": worker["state_epoch"],
                            "worker_scheduling_role": worker["scheduling_role"],
                            "gpu_limit_gpus": worker["gpu_limit_gpus"],
                            "admitted_as_borrow": admission_role == "borrow",
                        }
                    )
                pre_claim_snapshot = TaskRecord.from_dict(task.to_dict())
                mutation_fence()
                task.claim_control.update({"fencing_epoch": token, "active_claim": claim})
                task.attempt_control.update(
                    {
                        "current_attempt_id": attempt.attempt_id,
                        "current_attempt_number": attempt_number,
                        "next_attempt_number": attempt_number + 1,
                    }
                )
                task.state["projection"] = "running"
                # DEV-16: Retire any active Gather overlay in the same authoritative claim write.
                if task.is_ranked_queue and task.gather_state is not None:
                    clear_gather_overlay(task, bump_ready_generation=False)
                task.meta["revision"] += 1
                task.meta["updated_at"] = utc_now()

                claim_tx = execute_claim_transition(
                    cfg,
                    before_task=pre_claim_snapshot,
                    after_task=task,
                    attempt=attempt,
                    attempt_file=attempt_file,
                    fence=mutation_fence,
                    change_details={
                        "attempt_id": attempt.attempt_id,
                        "attempt_number": attempt_number,
                        "fencing_token": token,
                    },
                    task_writer=lambda c, t: save_task(c, t, mutation_fence=mutation_fence),
                    slot_lock_held=is_gpu_claim,
                )
                if claim_tx.truth_outcome is not TruthOutcome.COMMITTED:
                    box = [claim_tx]
                    outcome = claim_tx.truth_outcome
                    claim_tx = None
                    raise_transition_error(box, f"Claim transition failed with truth_outcome={outcome!r}")
                return {
                    "outcome": "claimed",
                    "attempt_id": attempt.attempt_id,
                    "attempt_number": attempt_number,
                    "fencing_token": token,
                    "reservation_id": offer["reservation_id"],
                    "gpu_ids": gpu_ids,
                    "cpu_slots": offer["cpu_slots"],
                }

    return no_claim("gather_changed")


def _rollback_project_io_claim_locked(
    cfg: RootConfig,
    task: TaskRecord,
    token: int,
    attempt_file: Path,
    attempt_persisted: bool,
) -> None:
    """Undo only the shared claim artifacts; the executor retains its offer."""
    claim = task.claim_control.get("active_claim") or {}
    if claim.get("fencing_token") != token:
        return
    with record_task_change(
        cfg,
        task,
        "claim_loss",
        details={
            "expected_attempt_id": claim.get("attempt_id"),
            "expected_fencing_token": token,
            "transition": "claim_materialization_failed",
            "reason": "attempt_materialization_failed",
        },
    ):
        archive_claim(cfg, task.task_id, claim, "attempt_materialization_failed")
        task.claim_control["active_claim"] = None
        task.attempt_control["current_attempt_id"] = None
        task.state.update({"projection": "queued", "reason": "attempt_materialization_failed"})
        task.meta["revision"] += 1
        task.meta["updated_at"] = utc_now()
        save_task(cfg, task)
    if attempt_persisted:
        try:
            attempt_file.unlink(missing_ok=True)
        except OSError:
            pass


def authorize_project_io_launch(
    cfg: RootConfig,
    claim_identity: Mapping[str, Any],
    *,
    launch_handoff_timeout_seconds: int | float,
    mutation_fence: Callable[[], None],
) -> dict[str, Any]:
    """Authorize one exact claim without touching local resource reservations or launching work."""
    identity = validate_launch_claim_identity(claim_identity)
    task_id = identity["task_id"]
    attempt_number = identity["attempt_number"]
    attempt_id = identity["attempt_id"]
    fencing_token = identity["fencing_token"]
    reservation_id = identity["reservation_id"]
    timeout_seconds = validate_launch_handoff_timeout_seconds(launch_handoff_timeout_seconds)

    def denied(reason: str) -> dict[str, Any]:
        return {"outcome": "denied", "claim_identity": identity, "reason": reason}

    def authorized(launch_id: str, resolved_timeout: int | float) -> dict[str, Any]:
        return {
            "outcome": "authorized",
            "claim_identity": identity,
            "launch_id": launch_id,
            "launch_handoff_timeout_seconds": validate_launch_handoff_timeout_seconds(resolved_timeout),
        }

    try:
        initial = load_task(cfg, task_id)
    except (FileNotFoundError, KeyError, ValueError):
        return denied("claim_not_current")
    if initial.task_id != task_id:
        return denied("claim_not_current")

    with authority_locks(cfg, initial):
        try:
            task = load_task(cfg, task_id)
        except (FileNotFoundError, KeyError, ValueError):
            return denied("claim_not_current")
        claim = task.claim_control.get("active_claim") or {}
        if (
            task.state.get("projection") != "running"
            or not claim_matches_attempt_identity(
                task,
                claim,
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                fencing_token=fencing_token,
                machine_name=cfg.machine_name,
                reservation_id=reservation_id,
                require_reservation_id=True,
            )
            or claim.get("launch_state") not in {"claimed", "starting"}
        ):
            return denied("claim_not_current")

        try:
            attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, attempt_number)))
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            return denied("attempt_not_current")
        if not attempt_matches_identity(
            attempt,
            task_id=task_id,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            machine_name=cfg.machine_name,
            reservation_id=reservation_id,
            require_reservation_id=True,
        ) or attempt.phase not in {"claimed", "starting"}:
            return denied("attempt_not_current")

        authority_mode = claim.get("authority_mode")
        if authority_mode not in {"bounded_lease", "holder_bound"}:
            return denied("authority_unavailable")

        # Once the Task-side launch gate commits, later pause, cancellation,
        # membership, or clock changes cannot revoke it. Exact replay either
        # returns the durable identity or repairs only its matching Attempt.
        if claim.get("launch_state") == "starting":
            launch_id = claim.get("launch_id")
            authorized_at = claim.get("launch_authorized_at")
            if not isinstance(launch_id, str) or not launch_id:
                return denied("attempt_not_current")
            if not valid_utc_timestamp(authorized_at):
                return denied("attempt_not_current")
            stored_timeout = claim.get("launch_handoff_timeout_seconds")
            if stored_timeout is None:
                stored_timeout = attempt.authorization.get("launch_handoff_timeout_seconds")
            try:
                if stored_timeout is not None:
                    stored_timeout = validate_launch_handoff_timeout_seconds(stored_timeout)
            except (TypeError, ValueError):
                return denied("attempt_not_current")

            def write_task(value: TaskRecord) -> None:
                atomic_replace(
                    task_path(cfg.shared_root, task_id),
                    value.to_dict(),
                    before_replace=lambda _stat: mutation_fence(),
                )

            try:
                _persist_starting_pair_locked(
                    cfg,
                    task,
                    attempt,
                    launch_id=launch_id,
                    authorized_at=authorized_at,
                    launch_handoff_timeout_seconds=stored_timeout,
                    mutation_fence=mutation_fence,
                    task_writer=write_task,
                )
            except (OwnershipTransitionConflict, TypeError, ValueError):
                return denied("attempt_not_current")
            refreshed_claim = task.claim_control.get("active_claim") or {}
            resolved_timeout = refreshed_claim.get("launch_handoff_timeout_seconds", stored_timeout)
            if resolved_timeout is None:
                resolved_timeout = timeout_seconds
            return authorized(launch_id, resolved_timeout)
        if not has_valid_authority_mode(claim, attempt):
            return denied("authority_unavailable")
        if claim.get("launch_state") != "claimed" or attempt.phase != "claimed":
            return denied("attempt_not_current")

        if is_cleanup_pending_on_task(task):
            return denied("cleanup_pending")
        try:
            if operation_exists(cfg, "cleanup", task_id):
                return denied("cleanup_pending")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            return denied("cleanup_pending")
        if task.control.get("cancellation_requested_at"):
            return denied("cancellation_pending")

        group: dict[str, Any] | None = None
        if task.group_name:
            try:
                group = read_group(cfg.shared_root, task.group_name)
                if has_active_cancellation(cfg, task, group):
                    return denied("cancellation_pending")
                if not group_allows(group, task, cfg.machine_name):
                    return denied("group_gate_closed")
            except (FileNotFoundError, OSError, RuntimeError, ValueError, KeyError, TypeError):
                return denied("group_gate_closed")

        if authority_mode == "bounded_lease":
            if not bounded_lease_is_current(claim, attempt):
                return denied("authority_unavailable")
            try:
                if not clock_capability(cfg).is_healthy:
                    return denied("clock_unhealthy")
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                return denied("clock_unhealthy")

        authorized_at = utc_now()
        launch_id = uuid.uuid4().hex
        details = {
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": fencing_token,
            "launch_id": launch_id,
        }
        # Group change journaling can make its own shared writes. Fence before
        # entering it, then fence immediately before the Task and Attempt writes.
        mutation_fence()
        with record_task_change(cfg, task, "launch", details=details, mutation_fence=mutation_fence):
            if group is not None:
                claim["group_dispatch_epoch"] = group["group"]["dispatch_epoch"]
                claim["group_worker_set_epoch"] = group["group"]["worker_set_epoch"]

            def write_task(value: TaskRecord) -> None:
                atomic_replace(
                    task_path(cfg.shared_root, task_id),
                    value.to_dict(),
                    before_replace=lambda _stat: mutation_fence(),
                )

            try:
                _persist_starting_pair_locked(
                    cfg,
                    task,
                    attempt,
                    launch_id=launch_id,
                    authorized_at=authorized_at,
                    launch_handoff_timeout_seconds=timeout_seconds,
                    mutation_fence=mutation_fence,
                    task_writer=write_task,
                )
            except OwnershipTransitionConflict:
                return denied("attempt_not_current")
        return authorized(launch_id, timeout_seconds)


def renew_project_io_attempt_lease(
    cfg: RootConfig,
    *,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    reservation_id: str | None,
    process_identity: Mapping[str, Any],
    expected_task_revision: int,
    expected_attempt_digest: str,
) -> dict[str, Any]:
    """Observe the lease requirement of an exact running holder without writing shared state."""

    def stale(reason: str, *, task_revision: int | None, attempt_digest: str | None) -> dict[str, Any]:
        return {
            "outcome": "observed_stale",
            "reason": reason,
            "lease_expires_at": None,
            "renew_after_seconds": None,
            "committed_revisions": {"task": task_revision, "attempt_digest": attempt_digest},
        }

    def read_attempt(attempt_file: Path) -> tuple[AttemptRecord | None, str | None]:
        try:
            raw = attempt_file.read_bytes()
        except FileNotFoundError:
            return None, None
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Attempt record must contain a JSON object.")
        return AttemptRecord.from_dict(value), hashlib.sha256(raw).hexdigest()

    initial = load_task(cfg, task_id)
    with authority_locks(cfg, initial):
        task = load_task(cfg, task_id)
        attempt_file = attempt_path(cfg.shared_root, task_id, attempt_number)
        attempt, attempt_digest = read_attempt(attempt_file)
        task_revision = task.meta.get("revision")
        if type(task_revision) is not int or task_revision < 0:
            raise ValueError("Task revision is malformed.")
        claim = task.claim_control.get("active_claim") or {}
        if not claim_matches_attempt_identity(
            task,
            claim,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            machine_name=cfg.machine_name,
        ):
            return stale("task_changed", task_revision=task_revision, attempt_digest=attempt_digest)
        if attempt is None or not attempt_matches_identity(
            attempt,
            task_id=task_id,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            machine_name=cfg.machine_name,
        ):
            return stale("attempt_changed", task_revision=task_revision, attempt_digest=attempt_digest)
        if claim.get("reservation_id") != reservation_id or attempt.reservation_id != reservation_id:
            return stale("reservation_changed", task_revision=task_revision, attempt_digest=attempt_digest)
        if not process_identity_fields_match(attempt, process_identity, fields=PROCESS_IDENTITY_FIELDS):
            return stale("process_changed", task_revision=task_revision, attempt_digest=attempt_digest)
        if attempt.phase != "running":
            return stale("attempt_not_running", task_revision=task_revision, attempt_digest=attempt_digest)

        if task_revision != expected_task_revision or attempt_digest != expected_attempt_digest:
            return stale("attempt_changed", task_revision=task_revision, attempt_digest=attempt_digest)
        if has_termination_request(task, claim, attempt):
            return {
                "outcome": "termination_requested",
                "reason": "termination_pending",
                "lease_expires_at": None,
                "renew_after_seconds": None,
                "committed_revisions": {"task": task_revision, "attempt_digest": attempt_digest},
            }
        if claim.get("authority_mode") != "holder_bound" or attempt.authority_mode != "holder_bound":
            return stale("attempt_changed", task_revision=task_revision, attempt_digest=attempt_digest)
        return {
            "outcome": "not_required",
            "reason": None,
            "lease_expires_at": None,
            "renew_after_seconds": None,
            "committed_revisions": {"task": task_revision, "attempt_digest": attempt_digest},
        }


def commit_project_io_shared_termination(
    cfg: RootConfig,
    *,
    machine_name: str,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    reservation_id: str | None,
    decision_id: str,
    decision_token: int,
    authority_outcome: str,
    reason: str,
    process_identity: Mapping[str, Any],
    expected_task_revision: int,
    expected_attempt_digest: str,
    mutation_fence: Callable[[], None],
) -> dict[str, Any]:
    """Commit one exact Project-I/O termination marker under shared authority locks."""

    def evidence(
        outcome: str,
        stale_reason: str | None,
        task: TaskRecord | None,
        attempt: AttemptRecord | None,
        attempt_digest: str | None,
        shared_commitment: str | None,
    ) -> dict[str, Any]:
        return {
            "outcome": outcome,
            "reason": stale_reason,
            "machine_name": machine_name,
            "task_id": task_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": fencing_token,
            "reservation_id": reservation_id,
            "decision_id": decision_id,
            "decision_token": decision_token,
            "authority_outcome": authority_outcome,
            "decision_reason": reason,
            "process_identity": dict(process_identity),
            "source_revisions": {"task": expected_task_revision, "attempt_digest": expected_attempt_digest},
            "committed_revisions": {
                "task": None if task is None else task.meta.get("revision"),
                "attempt_digest": attempt_digest,
            },
            "shared_commitment": shared_commitment,
            "authority_granted": False,
            "local_effects": [],
        }

    def read_attempt() -> tuple[AttemptRecord | None, str | None]:
        path = attempt_path(cfg.shared_root, task_id, attempt_number)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None, None
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Attempt record must contain a JSON object.")
        return AttemptRecord.from_dict(value), hashlib.sha256(raw).hexdigest()

    commitment_identity = {
        "machine_name": machine_name,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "fencing_token": fencing_token,
        "reservation_id": reservation_id,
        "decision_id": decision_id,
        "decision_token": decision_token,
        "authority_outcome": authority_outcome,
        "reason": reason,
        "process_identity": dict(process_identity),
        "source_revisions": {"task": expected_task_revision, "attempt_digest": expected_attempt_digest},
    }
    commitment_digest = hashlib.sha256(
        json.dumps(
            commitment_identity,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    try:
        initial = load_task(cfg, task_id)
    except FileNotFoundError:
        attempt, attempt_digest = read_attempt()
        return evidence("stale", "task_missing", None, attempt, attempt_digest, None)
    with authority_locks(cfg, initial):
        task = load_task(cfg, task_id)
        if task.depends_on_task_ids != initial.depends_on_task_ids:
            raise RuntimeError("Task dependency identity changed while Project-I/O locks were acquired.")
        attempt, attempt_digest = read_attempt()
        if attempt is None:
            return evidence("stale", "attempt_missing", task, None, None, None)
        claim = task.claim_control.get("active_claim") or {}
        if task.task_id != task_id or not attempt_matches_identity(
            attempt,
            task_id=task_id,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            machine_name=machine_name,
        ):
            return evidence("stale", "claim_not_current", task, attempt, attempt_digest, None)
        attempt_process_matches = process_identity_fields_match(attempt, process_identity)
        claim_identity_matches = claim_matches_attempt_identity(
            task,
            claim,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            machine_name=machine_name,
        )
        if not claim_identity_matches and not claim:
            terminal_pair = is_terminal_task_attempt_pair(task, attempt, attempt_number)
            if terminal_pair and attempt_process_matches and attempt.reservation_id == reservation_id:
                claim_paths = shared_paths(cfg.shared_root)
                for archive_dir in ("claim_archive", "claim_pending"):
                    path = claim_paths[archive_dir] / task_id / f"{fencing_token}.json"
                    try:
                        archived = read_json(path).get("claim_archive", {}).get("claim", {})
                    except FileNotFoundError:
                        continue
                    if (
                        archived.get("attempt_id") == attempt_id
                        and archived.get("attempt_number") == attempt_number
                        and archived.get("fencing_token") == fencing_token
                    ):
                        existing_decision_id = archived.get("termination_decision_id")
                        existing_decision_token = archived.get("termination_decision_token")
                        if (
                            existing_decision_id == decision_id
                            and existing_decision_token == decision_token
                            and archived.get("termination_commitment_digest") == commitment_digest
                        ):
                            return evidence("already_committed", None, task, attempt, attempt_digest, "committed")
                        if existing_decision_id is not None or existing_decision_token is not None:
                            return evidence("stale", "decision_conflict", task, attempt, attempt_digest, None)
            return evidence("stale", "claim_not_current", task, attempt, attempt_digest, None)
        if not claim_identity_matches:
            return evidence("stale", "claim_not_current", task, attempt, attempt_digest, None)
        existing_decision_id = claim.get("termination_decision_id")
        existing_decision_token = claim.get("termination_decision_token")
        if existing_decision_id is not None or existing_decision_token is not None:
            if (
                existing_decision_id == decision_id
                and existing_decision_token == decision_token
                and claim.get("termination_commitment_digest") == commitment_digest
            ):
                if (
                    claim.get("reservation_id") != reservation_id
                    or attempt.reservation_id != reservation_id
                    or not attempt_process_matches
                ):
                    return evidence("stale", "process_identity_mismatch", task, attempt, attempt_digest, None)
                return evidence("already_committed", None, task, attempt, attempt_digest, "committed")
            return evidence("stale", "decision_conflict", task, attempt, attempt_digest, None)
        if task.meta.get("revision") != expected_task_revision or attempt_digest != expected_attempt_digest:
            return evidence("stale", "source_revision_mismatch", task, attempt, attempt_digest, None)
        if task.state.get("projection") != "running":
            return evidence("stale", "task_phase_mismatch", task, attempt, attempt_digest, None)
        if claim.get("reservation_id") != reservation_id or attempt.reservation_id != reservation_id:
            return evidence("stale", "reservation_mismatch", task, attempt, attempt_digest, None)
        if attempt.phase != "running":
            return evidence("stale", "attempt_phase_mismatch", task, attempt, attempt_digest, None)
        if not attempt_process_matches:
            return evidence("stale", "process_identity_mismatch", task, attempt, attempt_digest, None)
        claim.update(
            {
                "termination_decision_id": decision_id,
                "termination_decision_token": decision_token,
                "termination_committed_at": utc_now(),
                "termination_commitment_digest": commitment_digest,
            }
        )
        task.meta["revision"] += 1
        task.meta["updated_at"] = utc_now()
        mutation_fence()
        save_task(cfg, task, mutation_fence=mutation_fence)
        return evidence("committed", None, task, attempt, attempt_digest, "committed")


def recover_project_io_orphaned_attempt(
    cfg: RootConfig,
    *,
    machine_name: str,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    reservation_id: str | None,
    process_identity: Mapping[str, Any],
    binding_signature: list[str] | tuple[str, ...],
    expected_task_revision: int | None,
    expected_attempt_digest: str | None,
    mutation_fence: Callable[[], None],
    replay_only: bool = False,
) -> dict[str, Any]:
    """Run the shared-only orphan recovery transaction for Project I/O."""
    return recover_orphaned_attempt_shared(
        cfg,
        machine_name=machine_name,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        expired_token=fencing_token,
        reservation_id=reservation_id,
        process_identity=process_identity,
        binding_signature=binding_signature,
        expected_task_revision=expected_task_revision,
        expected_attempt_digest=expected_attempt_digest,
        mutation_fence=mutation_fence,
        replay_only=replay_only,
    )


__all__ = [
    "authorize_project_io_launch",
    "claim_project_io_candidate",
    "commit_project_io_shared_termination",
    "is_task_claim_eligible",
    "recover_project_io_orphaned_attempt",
    "renew_project_io_attempt_lease",
]
