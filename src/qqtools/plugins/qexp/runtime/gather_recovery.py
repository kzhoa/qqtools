"""Bounded, fenced Gather sidecar reconciliation and L1 maintenance recovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from ..config_types import RootConfig
from ..infrastructure.clock import parse_utc
from .admission_contexts import LockedMutationContext, WriteHandle
from .dependencies import dependency_gate
from .gather import (
    GatherSlotRecord,
    list_gather_slots,
    read_gather_slot,
    unlink_gather_slot_if_matches,
    validate_gather_target_capability,
    write_gather_slot,
)
from .group_cancellation import has_active_cancellation
from .group_namespace import read_group
from .locks import gather_slot_locks, schema_writer_lock, sorted_group_locks, task_locks
from .mutation_contracts import PublicationOutcome, TaskTransitionKind, TruthOutcome
from .mutation_coordinator import MutationCoordinator, TruthWriteStep
from .paths import machine_registration_path, shared_paths
from .placement import base_placement, fits_worker_gpu_limit
from .records import TaskRecord, utc_now, validate_identifier
from .scheduling_mutations import clear_gather_overlay, retire_task_scheduling
from .store import read_json
from .tasks import load_task, save_task

DEFAULT_GATHER_RECOVERY_MAX_SLOTS = 8
DEFAULT_GATHER_RECHECK_INTERVAL_SECONDS = 30.0
DEFAULT_GPU_SNAPSHOT_MAX_AGE_SECONDS = 300.0
_MAX_GPU_SNAPSHOT_FUTURE_SKEW_SECONDS = 5.0

GatherSlotAction = Literal[
    "finalized_active",
    "unlinked_abandoned_arming",
    "unlinked_stale_lookup",
    "released_target_offline",
    "released_infeasible",
    "released_ineligible_task",
    "preserved",
    "deferred_uncertain",
    "skipped_concurrent_change",
    "corrupt_slot",
]

_TARGET_OFFLINE_REASONS = frozenset(
    {
        "registration_retired",
        "registration_lease_expired",
    }
)


@dataclass(frozen=True, slots=True)
class GatherSlotOutcome:
    """Result of reconciling a single derived Gather slot."""

    machine_name: str
    task_id: str | None
    gather_id: str | None
    generation: int | None
    action: GatherSlotAction
    reason: str | None = None
    mutated: bool = False


@dataclass(frozen=True, slots=True)
class GatherRecoveryStepResult:
    """Bounded result of a Gather maintenance reconciliation slice."""

    scanned: int
    mutated: int
    preserved: int
    uncertain: int
    corrupt: int
    more: bool
    next_cursor_machine: str | None
    next_check_at: datetime | None
    outcomes: tuple[GatherSlotOutcome, ...]


def _clear_task_gather_authoritatively(cfg: RootConfig, task: TaskRecord) -> None:
    """Clear ``T.scheduling.gather`` through MutationCoordinator for queued ranked Tasks."""
    previous = TaskRecord.from_dict(task.to_dict())
    now = utc_now()
    if task.is_ranked_queue and task.state.get("projection") == "queued" and task.scheduling is not None:
        clear_gather_overlay(task)
        task.meta["revision"] += 1
        task.meta["updated_at"] = now
        handle = WriteHandle(cfg)
        locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
        coordinator = MutationCoordinator(cfg)
        plan = coordinator.plan_transition(
            handle,
            TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
            previous_tasks=[previous],
            current_tasks=[task],
        )
        prepared = coordinator.prepare_locked(
            locked_ctx,
            plan,
            before_tasks=[previous],
            planned_after_tasks=[task],
        )
        truth_result = None
        publication_result = None
        clear_error: BaseException | None = None
        commit_started = False
        try:
            commit_started = True
            truth_result = coordinator.commit_truth(
                locked_ctx,
                prepared,
                write_steps=[TruthWriteStep("save_task", lambda: save_task(cfg, task))],
            )
            if truth_result.error is not None:
                raise truth_result.error
            publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
            if publication_result.error is not None:
                raise publication_result.error
        finally:
            if truth_result is None:
                coordinator.clear_intent(
                    locked_ctx,
                    prepared.op_id,
                    TruthOutcome.OUTCOME_UNKNOWN if commit_started else TruthOutcome.DEFINITELY_NOT_COMMITTED,
                    PublicationOutcome.UNKNOWN if commit_started else PublicationOutcome.NOT_PUBLISHED,
                )
            else:
                if publication_result is not None:
                    pub_outcome = publication_result.outcome
                elif truth_result.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED:
                    pub_outcome = PublicationOutcome.NOT_PUBLISHED
                else:
                    pub_outcome = PublicationOutcome.UNKNOWN
                _cleared, clear_error = coordinator.clear_intent(
                    locked_ctx,
                    prepared.op_id,
                    truth_result.outcome,
                    pub_outcome,
                )
        if clear_error is not None:
            raise clear_error
    else:
        retire_task_scheduling(task, clear_gather=True)
        task.meta["revision"] += 1
        task.meta["updated_at"] = now
        save_task(cfg, task)


def _read_fresh_structural_gpu_capacity(
    canonical_root: Path,
    machine_name: str,
    *,
    now: datetime,
    expected_registration_generation: str | None = None,
    max_age_seconds: float = DEFAULT_GPU_SNAPSHOT_MAX_AGE_SECONDS,
) -> int | None:
    """Return ``len(visible - draining)`` iff ``gpu.json`` is valid, fresh, and capacity_known."""
    gpu_path = shared_paths(canonical_root)["machines"] / machine_name / "state" / "gpu.json"
    try:
        gpu_doc = read_json(gpu_path)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    if not isinstance(gpu_doc, Mapping) or not isinstance(gpu_doc.get("gpu"), Mapping):
        return None
    gpu_section = gpu_doc["gpu"]

    if expected_registration_generation is not None:
        gpu_reg_gen = gpu_section.get("registration_generation")
        if not isinstance(gpu_reg_gen, str) or gpu_reg_gen != expected_registration_generation:
            return None

    observed_at = gpu_section.get("observed_at")
    if not isinstance(observed_at, str) or not observed_at:
        return None
    try:
        parsed_observed = parse_utc(observed_at)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed_observed.tzinfo is None or parsed_observed.utcoffset() is None:
        return None
    age = (now - parsed_observed.astimezone(timezone.utc)).total_seconds()
    if age < -_MAX_GPU_SNAPSHOT_FUTURE_SKEW_SECONDS or age > max_age_seconds:
        return None

    if gpu_section.get("capacity_known") is False:
        return None

    gpu_policy = gpu_section.get("gpu_policy")
    if isinstance(gpu_policy, Mapping):
        visible_status = gpu_policy.get("visible_status")
        if visible_status is not None and visible_status not in {"available", "empty"}:
            return None
        discovery_status = gpu_policy.get("discovery_status")
        if discovery_status in {"invalid", "unavailable"}:
            return None

    visible_raw = gpu_section.get("visible_gpus")
    if visible_raw is None:
        visible_raw = gpu_section.get("visible_gpu_ids")
    if visible_raw is None and isinstance(gpu_policy, Mapping):
        visible_raw = gpu_policy.get("visible_gpu_ids")
    if not isinstance(visible_raw, list) or any(type(gid) is not int or gid < 0 for gid in visible_raw):
        return None

    draining_raw = gpu_section.get("draining_gpus")
    if draining_raw is None:
        draining_raw = gpu_section.get("draining_gpu_ids")
    if draining_raw is None and isinstance(gpu_policy, Mapping):
        draining_raw = gpu_policy.get("draining_gpu_ids")
    if draining_raw is None:
        draining_raw = []
    if not isinstance(draining_raw, list) or any(type(gid) is not int or gid < 0 for gid in draining_raw):
        return None

    return len(set(visible_raw) - set(draining_raw))


def _check_task_permanent_infeasibility(
    cfg: RootConfig,
    canonical_root: Path,
    task: TaskRecord,
    machine_name: str,
    *,
    now: datetime,
    expected_registration_generation: str | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(infeasible_reason, uncertain_reason)`` for a queued matching Gather Task."""
    if task.spec.lane != "gpu" or int(task.spec.requested_gpus or 0) < 1:
        return "gather_released_infeasible", None
    requested_gpus = int(task.spec.requested_gpus)

    if not base_placement(task).allows_machine(machine_name):
        return "gather_released_infeasible", None

    if task.group_name is not None:
        try:
            gdoc = read_group(canonical_root, task.group_name, should_request_repair=False)
        except FileNotFoundError:
            return "gather_released_infeasible", None
        except (OSError, ValueError, TypeError):
            return None, "group_unreadable"

        if has_active_cancellation(cfg, task, gdoc):
            return "gather_released_infeasible", None

        group_body = gdoc.get("group") if isinstance(gdoc, Mapping) else None
        if not isinstance(group_body, Mapping):
            return None, "group_malformed"
        if group_body.get("dispatch_state") != "active":
            return "gather_released_infeasible", None

        worker_set = group_body.get("worker_set")
        worker = worker_set.get(machine_name) if isinstance(worker_set, Mapping) else None
        if not isinstance(worker, Mapping):
            return "gather_released_infeasible", None
        if worker.get("state") != "active":
            return "gather_released_infeasible", None
        if worker.get("scheduling_role") == "borrow":
            return "gather_released_infeasible", None
        gpu_limit = worker.get("gpu_limit_gpus")
        if gpu_limit is not None and not fits_worker_gpu_limit(requested_gpus, int(gpu_limit)):
            return "gather_released_infeasible", None

    c_structural = _read_fresh_structural_gpu_capacity(
        canonical_root,
        machine_name,
        now=now,
        expected_registration_generation=expected_registration_generation,
    )
    if c_structural is not None and c_structural < requested_gpus:
        return "gather_released_infeasible", None

    return None, None


def _is_task_ineligible_for_active_gather(cfg: RootConfig, task: TaskRecord) -> tuple[bool, str | None]:
    """Return ``(ineligible, uncertain_reason)`` for non-queued/paused/claimed/non-ready Tasks."""
    if not task.is_ranked_queue or task.scheduling is None:
        return True, None
    if task.state.get("projection") != "queued":
        return True, None
    if task.is_paused:
        return True, None
    if task.control.get("cancellation_requested_at") is not None:
        return True, None
    if task.claim_control.get("active_claim") is not None:
        return True, None
    try:
        gate = dependency_gate(cfg, task)
    except (OSError, ValueError, TypeError):
        return False, "dependency_gate_unreadable"
    if not gate.is_ready:
        return True, None
    return False, None


def _is_target_confirmed_offline(
    cap_reason: str | None, cap_detail: str | None, cap_reg_gen: str | None, slot: GatherSlotRecord
) -> bool:
    if cap_reason in _TARGET_OFFLINE_REASONS:
        return True
    if cap_reason == "registration_not_eligible" and cap_detail == "state='superseded'":
        return True
    if cap_reg_gen is not None and cap_reg_gen != slot.registration_generation:
        return True
    return False


def _release_matching_slot_locked(
    cfg: RootConfig,
    canonical_root: Path,
    slot: GatherSlotRecord,
    task: TaskRecord,
    *,
    action: GatherSlotAction,
    reason: str,
) -> GatherSlotOutcome:
    _clear_task_gather_authoritatively(cfg, task)
    unlink_gather_slot_if_matches(
        canonical_root,
        slot.machine_name,
        gather_id=slot.gather_id,
        generation=slot.generation,
        task_id=slot.task_id,
    )
    return GatherSlotOutcome(
        machine_name=slot.machine_name,
        task_id=slot.task_id,
        gather_id=slot.gather_id,
        generation=slot.generation,
        action=action,
        reason=reason,
        mutated=True,
    )


def reconcile_gather_slot(
    cfg: RootConfig,
    machine_name: str,
    *,
    now_utc: datetime | None = None,
    max_retries: int = 2,
) -> GatherSlotOutcome:
    """Reconcile one Gather slot under strict global lock order and ABA fences."""
    validate_identifier(machine_name, "machine_name")
    canonical_root = cfg.shared_root.resolve()
    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)

    for _attempt in range(max(1, max_retries)):
        try:
            pre_slot = read_gather_slot(canonical_root, machine_name)
        except (OSError, ValueError, TypeError) as exc:
            return GatherSlotOutcome(
                machine_name=machine_name,
                task_id=None,
                gather_id=None,
                generation=None,
                action="corrupt_slot",
                reason=str(exc),
                mutated=False,
            )
        if pre_slot is None:
            return GatherSlotOutcome(
                machine_name=machine_name,
                task_id=None,
                gather_id=None,
                generation=None,
                action="preserved",
                reason="slot_absent",
                mutated=False,
            )

        group_names = [pre_slot.group_name] if pre_slot.group_name is not None else []
        with schema_writer_lock(cfg, require_narrow=True):
            with sorted_group_locks(canonical_root, group_names):
                with task_locks(canonical_root, [pre_slot.task_id]):
                    with gather_slot_locks(canonical_root, [machine_name]):
                        try:
                            slot = read_gather_slot(canonical_root, machine_name)
                        except (OSError, ValueError, TypeError) as exc:
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=None,
                                gather_id=None,
                                generation=None,
                                action="corrupt_slot",
                                reason=str(exc),
                                mutated=False,
                            )
                        if slot is None:
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=None,
                                gather_id=None,
                                generation=None,
                                action="preserved",
                                reason="slot_absent",
                                mutated=False,
                            )
                        if (
                            slot.task_id != pre_slot.task_id
                            or slot.group_name != pre_slot.group_name
                            or slot.gather_id != pre_slot.gather_id
                            or slot.generation != pre_slot.generation
                        ):
                            # Slot occupant or identity changed while acquiring locks; retry with new lock scope.
                            continue

                        try:
                            task = load_task(cfg, slot.task_id)
                        except FileNotFoundError:
                            unlinked = unlink_gather_slot_if_matches(
                                canonical_root,
                                machine_name,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                task_id=slot.task_id,
                            )
                            action: GatherSlotAction = (
                                "unlinked_abandoned_arming" if slot.state == "arming" else "unlinked_stale_lookup"
                            )
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=slot.task_id,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                action=action,
                                reason="task_missing",
                                mutated=unlinked,
                            )
                        except (OSError, ValueError, TypeError) as exc:
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=slot.task_id,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                action="deferred_uncertain",
                                reason=f"task_unreadable:{type(exc).__name__}",
                                mutated=False,
                            )

                        matches_task = slot.matches_overlay(task.gather_state)
                        if not matches_task:
                            unlinked = unlink_gather_slot_if_matches(
                                canonical_root,
                                machine_name,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                task_id=slot.task_id,
                            )
                            action = "unlinked_abandoned_arming" if slot.state == "arming" else "unlinked_stale_lookup"
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=slot.task_id,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                action=action,
                                reason="task_overlay_mismatch",
                                mutated=unlinked,
                            )

                        ineligible, uncertain_reason = _is_task_ineligible_for_active_gather(cfg, task)
                        if uncertain_reason is not None:
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=slot.task_id,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                action="deferred_uncertain",
                                reason=uncertain_reason,
                                mutated=False,
                            )
                        if ineligible:
                            return _release_matching_slot_locked(
                                cfg,
                                canonical_root,
                                slot,
                                task,
                                action="released_ineligible_task",
                                reason="task_not_eligible",
                            )

                        if slot.state == "arming":
                            write_gather_slot(canonical_root, replace(slot, state="active"))
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=slot.task_id,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                action="finalized_active",
                                reason="arming_finalized",
                                mutated=True,
                            )

                        cap = validate_gather_target_capability(
                            cfg,
                            machine_name,
                            now_utc=now,
                            require_gpu_policy=False,
                        )
                        if _is_target_confirmed_offline(
                            cap.reason,
                            cap.detail,
                            cap.registration_generation,
                            slot,
                        ):
                            return _release_matching_slot_locked(
                                cfg,
                                canonical_root,
                                slot,
                                task,
                                action="released_target_offline",
                                reason="gather_released_target_offline",
                            )

                        infeasible_reason, infeasible_uncertain = _check_task_permanent_infeasibility(
                            cfg,
                            canonical_root,
                            task,
                            machine_name,
                            now=now,
                            expected_registration_generation=slot.registration_generation,
                        )
                        if infeasible_reason is not None:
                            return _release_matching_slot_locked(
                                cfg,
                                canonical_root,
                                slot,
                                task,
                                action="released_infeasible",
                                reason=infeasible_reason,
                            )
                        if infeasible_uncertain is not None:
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=slot.task_id,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                action="deferred_uncertain",
                                reason=infeasible_uncertain,
                                mutated=False,
                            )

                        if not cap.eligible:
                            return GatherSlotOutcome(
                                machine_name=machine_name,
                                task_id=slot.task_id,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                action="deferred_uncertain",
                                reason=cap.reason or "target_uncertain",
                                mutated=False,
                            )

                        return GatherSlotOutcome(
                            machine_name=machine_name,
                            task_id=slot.task_id,
                            gather_id=slot.gather_id,
                            generation=slot.generation,
                            action="preserved",
                            reason="active_healthy",
                            mutated=False,
                        )

    return GatherSlotOutcome(
        machine_name=machine_name,
        task_id=None,
        gather_id=None,
        generation=None,
        action="skipped_concurrent_change",
        reason="retry_budget_exhausted",
        mutated=False,
    )


def _earliest_slot_recheck_at(
    canonical_root: Path,
    remaining_machines: list[str],
    *,
    now: datetime,
    default_interval: float,
) -> datetime | None:
    if not remaining_machines:
        return None
    earliest = now + timedelta(seconds=default_interval)
    min_allowed = now + timedelta(seconds=1.0)
    for machine_name in remaining_machines:
        reg_path = machine_registration_path(canonical_root, machine_name)
        try:
            reg_doc = read_json(reg_path)
            reg = reg_doc.get("registration") if isinstance(reg_doc, Mapping) else None
            expiry_raw = reg.get("eligibility_expires_at") if isinstance(reg, Mapping) else None
            if isinstance(expiry_raw, str) and expiry_raw:
                expiry = parse_utc(expiry_raw).astimezone(timezone.utc)
                if expiry < earliest:
                    earliest = max(min_allowed, expiry)
        except (OSError, ValueError, TypeError, OverflowError):
            continue
    return earliest


def reconcile_gather_slots(
    cfg: RootConfig,
    *,
    max_slots: int = DEFAULT_GATHER_RECOVERY_MAX_SLOTS,
    start_after_machine: str | None = None,
    now_utc: datetime | None = None,
) -> GatherRecoveryStepResult:
    """Scan ``list_gather_slots`` and reconcile a bounded slice of Gather slots."""
    if max_slots < 1:
        raise ValueError("max_slots must be >= 1.")
    canonical_root = cfg.shared_root.resolve()
    now = now_utc.astimezone(timezone.utc) if now_utc is not None else datetime.now(timezone.utc)

    listing = list_gather_slots(canonical_root)
    ordered_slots = sorted(listing.slots, key=lambda item: item.machine_name)
    if start_after_machine and ordered_slots:
        after_idx = next(
            (idx for idx, item in enumerate(ordered_slots) if item.machine_name > start_after_machine),
            0,
        )
        ordered_slots = ordered_slots[after_idx:] + ordered_slots[:after_idx]

    batch = ordered_slots[:max_slots]
    outcomes: list[GatherSlotOutcome] = []
    mutated = 0
    preserved = 0
    uncertain = 0
    corrupt = len(listing.corrupt)
    concurrent_skips = 0
    remaining_machines: list[str] = [item.machine_name for item in ordered_slots[max_slots:]]

    for slot in batch:
        outcome = reconcile_gather_slot(cfg, slot.machine_name, now_utc=now)
        outcomes.append(outcome)
        if outcome.mutated:
            mutated += 1
        if outcome.action == "preserved":
            preserved += 1
            if outcome.reason != "slot_absent":
                remaining_machines.append(slot.machine_name)
        elif outcome.action == "finalized_active":
            remaining_machines.append(slot.machine_name)
        elif outcome.action == "deferred_uncertain":
            uncertain += 1
            remaining_machines.append(slot.machine_name)
        elif outcome.action == "corrupt_slot":
            corrupt += 1
        elif outcome.action == "skipped_concurrent_change":
            concurrent_skips += 1
            remaining_machines.append(slot.machine_name)

    more = len(ordered_slots) > max_slots or concurrent_skips > 0
    next_cursor_machine = batch[-1].machine_name if batch else None
    next_check_at = _earliest_slot_recheck_at(
        canonical_root,
        remaining_machines,
        now=now,
        default_interval=DEFAULT_GATHER_RECHECK_INTERVAL_SECONDS,
    )
    if next_check_at is None and corrupt > 0:
        next_check_at = now + timedelta(seconds=DEFAULT_GATHER_RECHECK_INTERVAL_SECONDS)

    return GatherRecoveryStepResult(
        scanned=len(batch),
        mutated=mutated,
        preserved=preserved,
        uncertain=uncertain,
        corrupt=corrupt,
        more=more,
        next_cursor_machine=next_cursor_machine,
        next_check_at=next_check_at,
        outcomes=tuple(outcomes),
    )


__all__ = [
    "DEFAULT_GATHER_RECHECK_INTERVAL_SECONDS",
    "DEFAULT_GATHER_RECOVERY_MAX_SLOTS",
    "DEFAULT_GPU_SNAPSHOT_MAX_AGE_SECONDS",
    "GatherRecoveryStepResult",
    "GatherSlotAction",
    "GatherSlotOutcome",
    "reconcile_gather_slot",
    "reconcile_gather_slots",
]
