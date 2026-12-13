"""Durable generation-safe ready liveness projection."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from ..dependencies import DependencyGate, dependency_gate
from ..group_namespace import GroupNotPublished, GroupPublicationUnavailable, read_group
from ..locks import exclusive, schema_lock, schema_writer_lock
from ..paths import group_path, ready_state_path, shared_paths, task_path
from ..project_activation import project_activation_transaction
from ..project_format import validate_project_format
from ..records import TaskRecord, normalize_group_record, utc_now, validate_identifier
from ..store import DirectorySyncBatch, atomic_replace, check_mutation_fence, iter_json, read_json
from ..submission_control import SubmissionControlUnavailable, read_submission_state
from ..work_budget import SliceBudget
from . import primary_candidates, routes, state
from .diagnostics import ReadyDiagnostic, classification_diagnostic, diagnostic, exception_fields, safe_identifier
from .group_members import (
    group_ready_members_state,
    is_group_ready_member_projection_usable,
    publish_group_ready_member,
    read_group_ready_members,
    retire_group_ready_member,
)
from .records import ReadyMarkerRef, ReadyScope

ReadyClassification = Literal["claimable", "temporarily_unavailable", "permanently_stale", "corrupt"]
_READY_MARKER_READ_ATTEMPTS = 3
_READY_MARKER_RETRY_DELAY_SECONDS = 0.01


@dataclass(frozen=True, slots=True)
class ReadyClassificationResult:
    classification: ReadyClassification
    reason: str
    task: TaskRecord | None = None
    diagnostic: ReadyDiagnostic | None = None


def _classification_result(
    cfg: object,
    reference: ReadyMarkerRef | None,
    classification: ReadyClassification,
    reason: str,
    task: TaskRecord | None = None,
    *,
    marker: dict[str, Any] | None = None,
    exception: BaseException | None = None,
    diagnostic_value: ReadyDiagnostic | None = None,
) -> ReadyClassificationResult:
    """Build a classification while retaining a typed degradation observation."""
    if classification != "corrupt":
        return ReadyClassificationResult(classification, reason, task, diagnostic_value)
    if diagnostic_value is None:
        diagnostic_value = classification_diagnostic(
            reason,
            reference,
            task=task,
            marker=marker,
            exception=exception,
        )
    return ReadyClassificationResult(classification, reason, task, diagnostic_value)


def is_primary_ready_index_active(cfg: object) -> bool:
    """Return whether the primary-only candidate projection is usable."""
    return primary_candidates.is_projection_active(cfg) and is_group_ready_member_projection_usable(cfg)


def begin_primary_ready_index_rebuild(cfg: object, build_id: str) -> None:
    """Initialize the ready layout before starting a candidate-only rebuild."""
    state.ensure_ready_layout(cfg)
    primary_candidates.begin_primary_ready_index_rebuild(cfg, build_id)


def rebuild_primary_ready_candidate(
    cfg: object,
    build_id: str,
    task: TaskRecord,
    reference: ReadyMarkerRef,
) -> None:
    """Publish one owner-fenced primary candidate during an incremental rebuild."""
    primary_candidates.rebuild_primary_ready_candidate(cfg, build_id, task, reference)


def complete_primary_ready_index_rebuild(cfg: object, build_id: str) -> None:
    """Activate one fully populated owner-fenced primary candidate rebuild."""
    primary_candidates.complete_primary_ready_index_rebuild(cfg, build_id)


def delete_stale_ready_marker(cfg: object, reference: ReadyMarkerRef) -> bool:
    """Recheck authoritative generation immediately before exact stale deletion."""
    result = classify_ready_marker(cfg, reference)
    if result.classification != "permanently_stale":
        return False
    return delete_ready_marker(cfg, reference.task_id, reference.generation)


def _has_primary_ready_demand(cfg: object, task: TaskRecord) -> bool:
    """Return whether a marker can represent primary demand on this project."""
    if not task.group_name:
        return True
    group = read_group(cfg.shared_root, task.group_name)
    normalize_group_record(group)
    workers = group["group"]["worker_set"]
    if task.placement_runtime["queue_scope"] == "home":
        worker = workers.get(task.placement_policy["home_machine"])
        return worker is not None and worker["scheduling_role"] == "primary"
    return any(worker["scheduling_role"] == "primary" for worker in workers.values())


def sync_primary_ready_group(
    cfg: object,
    group_name: str,
    *,
    previous_workers: dict[str, dict[str, Any]],
) -> None:
    """Refresh primary candidates affected by a Group worker-role mutation."""
    with primary_candidates.projection_lock(cfg):
        if not primary_candidates.can_update_projection_under_lock(cfg):
            return
        if group_ready_members_state(cfg) in {"building", "active"}:
            entries = read_group_ready_members(cfg, group_name)
            if not entries:
                return
            group = read_group(cfg.shared_root, group_name)
            normalize_group_record(group)
            current_workers = group["group"]["worker_set"]
            for entry in entries:
                reference = ReadyMarkerRef(
                    entry["task_id"],
                    entry["generation"],
                    entry["queue_scope"],
                    entry["home_machine"],
                    entry["partition"],
                    entry["catalog_page"],
                    entry["marker_name"],
                )
                primary_candidates.sync_member_candidate_under_lock(
                    cfg, reference, previous_workers=previous_workers, current_workers=current_workers
                )
            return
        for path in iter_json(shared_paths(cfg.shared_root)["tasks"]):
            task = TaskRecord.from_dict(read_json(path))
            if task.group_name != group_name or not task_should_have_ready_marker(task):
                continue
            reference = routes.reference_for_generation(cfg, task.task_id, task.ready_generation)
            if reference is not None:
                primary_candidates.sync_task_candidate_under_lock(cfg, task, reference)


def primary_projection_routes_for_group(
    cfg: object,
    group_name: str,
) -> list[tuple[ReadyScope, str]]:
    """Return every authoritative route whose candidates a Group sync can alter."""
    primary_routes: set[tuple[ReadyScope, str]] = set()
    if group_ready_members_state(cfg) == "active":
        for entry in read_group_ready_members(cfg, group_name):
            primary_routes.add((entry["queue_scope"], entry["home_machine"]))
        return sorted(primary_routes)
    for path in iter_json(shared_paths(cfg.shared_root)["tasks"]):
        task = TaskRecord.from_dict(read_json(path))
        if task.group_name != group_name or not task_should_have_ready_marker(task):
            continue
        reference = routes.reference_for_generation(cfg, task.task_id, task.ready_generation)
        if reference is not None:
            primary_routes.add((reference.queue_scope, reference.home_machine))
    return sorted(primary_routes)


def write_ready_marker(
    cfg: object,
    task: TaskRecord,
    *,
    generation: int,
    source_transition: str,
    source_revision: int,
    target_revision: int,
    reference: ReadyMarkerRef | None = None,
) -> ReadyMarkerRef:
    """Durably write a target generation before its Task transition commits."""
    if generation <= task.ready_generation:
        raise ValueError("target ready generation must exceed current generation.")
    scope = task.placement_runtime["queue_scope"]
    if reference is None:
        reference = routes.reserve_slot(cfg, task.task_id, generation, scope, task.placement_policy["home_machine"])
    reservation_path = routes.reservation_path(cfg.shared_root, task.task_id, generation)
    if not reservation_path.exists():
        raise RuntimeError("ready reservation disappeared before marker publication.")
    if (
        reference.task_id != task.task_id
        or reference.generation != generation
        or reference.queue_scope != scope
        or reference.home_machine != task.placement_policy["home_machine"]
    ):
        raise ValueError("ready reservation does not match the target Task route.")
    marker_value = {
        "schema_version": state.READY_PROTOCOL_VERSION,
        "task_id": task.task_id,
        "generation": generation,
        "source_transition": source_transition,
        "source_revision": source_revision,
        "target_revision": target_revision,
        "queue_scope": scope,
        "home_machine": task.placement_policy["home_machine"],
        "group_name": task.group_name,
        "submission_operation_id": task.submission_operation_id,
        "created_at": utc_now(),
    }
    if task.spec.is_cpu_only:
        marker_value.update({"lane": "cpu", "requested_cpus": task.spec.requested_cpus})
    else:
        marker_value.update({"lane": "gpu", "requested_gpus": task.spec.requested_gpus})
    marker = {"ready_marker": marker_value}
    if _has_primary_ready_demand(cfg, task):
        with routes.primary_route_update_transaction(cfg, [(scope, reference.home_machine)], lanes=(task.spec.lane,)):
            atomic_replace(routes.marker_path(cfg.shared_root, reference), marker, verify_inode=False)
            publish_group_ready_member(cfg, task, reference)
            primary_candidates.sync_task_candidate(cfg, task, reference)
    else:
        atomic_replace(routes.marker_path(cfg.shared_root, reference), marker, verify_inode=False)
        publish_group_ready_member(cfg, task, reference)
    return reference


def commit_ready_publication(
    cfg: object,
    task: TaskRecord,
    generation: int | None = None,
) -> bool:
    """Commit a ready publication after its authoritative Task write succeeds."""
    target_generation = generation if generation is not None else task.ready_generation
    if target_generation <= 0:
        return False
    reference = routes.reference_for_generation(cfg, task.task_id, target_generation)
    if reference is None:
        return False
    if target_generation != task.ready_generation:
        raise ValueError("ready publication generation does not match Task truth.")
    return routes.commit_publication(cfg, reference)


def delete_ready_marker(cfg: object, task_id: str, generation: int) -> bool:
    """Delete only the exact generation and its slot reservation."""
    path = routes.reservation_path(cfg.shared_root, task_id, generation)
    if not path.exists():
        return False
    try:
        record = read_json(path)["ready_reservation"]
    except FileNotFoundError:
        return False
    reference = ReadyMarkerRef(
        task_id,
        generation,
        record["queue_scope"],
        record["home_machine"],
        record["partition"],
        record["catalog_page"],
        record["marker_name"],
    )
    is_primary = True
    lane = "gpu"
    group_name: str | None = None
    try:
        marker = read_json(routes.marker_path(cfg.shared_root, reference))["ready_marker"]
        lane = marker["lane"]
        group_name = marker.get("group_name")
        if group_name:
            group = read_group(cfg.shared_root, group_name)
            normalize_group_record(group)
            workers = group["group"]["worker_set"]
            if reference.queue_scope == "home":
                worker = workers.get(reference.home_machine)
                is_primary = worker is not None and worker["scheduling_role"] == "primary"
            else:
                is_primary = any(worker["scheduling_role"] == "primary" for worker in workers.values())
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        is_primary = True
    route_key = routes.route_key(reference.queue_scope, reference.home_machine)
    lock_path = shared_paths(cfg.shared_root)["ready_locks"] / f"{route_key}.lock"
    with exclusive(lock_path):
        allocator_path: Path | None = None
        allocator: dict[str, Any] | None = None
        if is_primary:
            allocator_path, allocator = routes.load_or_create_allocator_under_lock(cfg.shared_root, route_key)
            control = allocator["ready_allocator"]
            routes.ensure_primary_lane_revisions(control)
            control["primary_state"] = "updating"
            control["revision"] += 1
            atomic_replace(allocator_path, allocator, verify_inode=False)
        marker_path = routes.marker_path(cfg.shared_root, reference)
        check_mutation_fence(marker_path)
        marker_path.unlink(missing_ok=True)
        partition_path = routes.partition_record_path(
            cfg.shared_root,
            reference.queue_scope,
            reference.home_machine,
            reference.partition,
        )
        if partition_path.exists():
            partition_record = read_json(partition_path)
            partition = partition_record["ready_partition"]
            partition["slots"] = [name for name in partition["slots"] if name != reference.marker_name]
            partition["revision"] += 1
            sealed_empty = not partition["slots"] and bool(partition.get("sealed"))
            if sealed_empty:
                check_mutation_fence(partition_path)
                partition_path.unlink(missing_ok=True)
                catalog_path = routes.catalog_path(cfg.shared_root, route_key, reference.catalog_page)
                if catalog_path.exists():
                    page = read_json(catalog_path)
                    catalog = page["ready_catalog"]
                    catalog["partitions"] = [item for item in catalog["partitions"] if item != reference.partition]
                    catalog["revision"] += 1
                    atomic_replace(catalog_path, page, verify_inode=False)
                if allocator is not None:
                    control = allocator["ready_allocator"]
                    if control.get("current_partition") == reference.partition:
                        control["current_partition"] = None
                else:
                    non_primary_alloc_path = routes.allocator_path(cfg.shared_root, route_key)
                    if non_primary_alloc_path.exists():
                        non_primary_alloc = read_json(non_primary_alloc_path)
                        control = non_primary_alloc["ready_allocator"]
                        control["revision"] += 1
                        if control.get("current_partition") == reference.partition:
                            control["current_partition"] = None
                        atomic_replace(non_primary_alloc_path, non_primary_alloc, verify_inode=False)
            else:
                atomic_replace(partition_path, partition_record, verify_inode=False)
                if allocator is None:
                    non_primary_alloc_path = routes.allocator_path(cfg.shared_root, route_key)
                    if non_primary_alloc_path.exists():
                        non_primary_alloc = read_json(non_primary_alloc_path)
                        non_primary_alloc["ready_allocator"]["revision"] += 1
                        atomic_replace(non_primary_alloc_path, non_primary_alloc, verify_inode=False)
        check_mutation_fence(path)
        path.unlink(missing_ok=True)
        if group_name:
            retire_group_ready_member(cfg, group_name, task_id, generation)
        primary_candidates.remove_candidate_for_reference(cfg, reference)
        if is_primary and allocator_path is not None and allocator is not None:
            control = allocator["ready_allocator"]
            control["revision"] += 1
            control["primary_revision"] = control.get("primary_revision", control["revision"]) + 1
            control["primary_lane_revisions"][lane] += 1
            control["primary_state"] = "active"
            atomic_replace(allocator_path, allocator, verify_inode=False)
    return True


def prepare_ready_transition(
    cfg: object,
    task: TaskRecord,
    source_transition: str,
    *,
    target_revision: int | None = None,
    reference: ReadyMarkerRef | None = None,
) -> tuple[int, int]:
    """Write a new marker and return the old/new generation pair."""
    old_generation = task.ready_generation
    new_generation = old_generation + 1
    write_ready_marker(
        cfg,
        task,
        generation=new_generation,
        source_transition=source_transition,
        source_revision=task.meta["revision"],
        target_revision=target_revision or task.meta["revision"] + 1,
        reference=reference,
    )
    task.ready_generation = new_generation
    return old_generation, new_generation


def retire_previous_ready_generation(cfg: object, old_generation: int, task: TaskRecord) -> None:
    if old_generation > 0 and old_generation != task.ready_generation:
        try:
            delete_ready_marker(cfg, task.task_id, old_generation)
        except (OSError, KeyError, TypeError, ValueError):
            return


def discard_ready_generation(cfg: object, task_id: str, generation: int) -> None:
    """Best-effort cleanup for a transition that did not commit Task truth."""
    try:
        delete_ready_marker(cfg, task_id, generation)
    except (OSError, KeyError, TypeError, ValueError):
        return


def retire_current_ready_generation(cfg: object, task: TaskRecord) -> None:
    from ..project_format import is_ranked_queue_project

    if is_ranked_queue_project(cfg):
        return
    if task.ready_generation > 0:
        try:
            delete_ready_marker(cfg, task.task_id, task.ready_generation)
        except (OSError, KeyError, TypeError, ValueError):
            return


def _is_ready_publication_pending(
    cfg: object,
    reference: ReadyMarkerRef,
    task: TaskRecord,
    *,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> bool:
    """Return whether a valid future generation is still being published."""
    if reference.generation <= task.ready_generation:
        return False
    try:
        reservation = routes.reference_for_generation(
            cfg, reference.task_id, reference.generation, read_json_fn=read_json_fn
        )
    except OSError:
        return True
    if reservation is None:
        return False
    if (
        reservation.queue_scope != reference.queue_scope
        or reservation.partition != reference.partition
        or reservation.catalog_page != reference.catalog_page
        or reservation.marker_name != reference.marker_name
    ):
        return False
    return reference.queue_scope == "shared" or reservation.home_machine == reference.home_machine


def _publication_commit_pending(
    cfg: object,
    reference: ReadyMarkerRef,
    task: TaskRecord,
    *,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> bool:
    """Return whether a current generation still needs its publication commit."""
    try:
        return (
            reference.generation == task.ready_generation
            and routes.publication_state(cfg, reference, read_json_fn=read_json_fn) == routes.READY_PUBLICATION_PENDING
        )
    except FileNotFoundError:
        return False
    except OSError:
        return True
    except (KeyError, TypeError, ValueError):
        return False


def _recheck_missing_ready_marker(
    cfg: object,
    reference: ReadyMarkerRef,
) -> dict[str, Any] | ReadyClassificationResult:
    """Recheck a missing marker against Task truth while its route is stable."""
    route_key = routes.route_key(reference.queue_scope, reference.home_machine)
    lock_path = shared_paths(cfg.shared_root)["ready_locks"] / f"{route_key}.lock"
    with exclusive(lock_path):
        task_file = task_path(cfg.shared_root, reference.task_id)
        if not task_file.exists():
            return _classification_result(cfg, reference, "permanently_stale", "task_missing")
        try:
            task = TaskRecord.from_dict(read_json(task_file))
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return _classification_result(cfg, reference, "corrupt", "task_invalid", exception=exc)
        if _is_ready_publication_pending(cfg, reference, task) or _publication_commit_pending(cfg, reference, task):
            return _classification_result(cfg, reference, "temporarily_unavailable", "marker_publication_pending", task)
        if reference.generation != task.ready_generation:
            return _classification_result(cfg, reference, "permanently_stale", "generation_superseded", task)
        if reference.queue_scope != task.placement_runtime.get(
            "queue_scope"
        ) or reference.home_machine != task.placement_policy.get("home_machine"):
            return _classification_result(cfg, reference, "corrupt", "route_mismatch", task)
        if task.state.get("projection") != "queued" or task.claim_control.get("active_claim"):
            return _classification_result(cfg, reference, "permanently_stale", "task_not_queued", task)
        if (
            task.control.get("cleanup_operation_id")
            or task.control.get("cleanup_state")
            or task.control.get("cancellation_requested_at")
        ):
            return _classification_result(cfg, reference, "permanently_stale", "task_controlled", task)
        try:
            return read_json(routes.marker_path(cfg.shared_root, reference))["ready_marker"]
        except FileNotFoundError:
            partition_path = routes.partition_record_path(
                cfg.shared_root,
                reference.queue_scope,
                reference.home_machine,
                reference.partition,
            )
            try:
                slots = read_json(partition_path)["ready_partition"]["slots"]
            except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
                if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError):
                    return _classification_result(cfg, reference, "corrupt", "marker_invalid", task, exception=exc)
                return _classification_result(
                    cfg,
                    reference,
                    "corrupt",
                    "marker_missing_unindexed",
                    task,
                    diagnostic_value=diagnostic(
                        "marker_missing",
                        stage="marker_truth",
                        task_id=reference.task_id,
                        generation=reference.generation,
                        indexed=False,
                        task_projection=task.state.get("projection", "unobserved"),
                        active_claim=bool(task.claim_control.get("active_claim")),
                    ),
                )
            if isinstance(slots, list) and reference.marker_name in slots:
                return _classification_result(
                    cfg,
                    reference,
                    "corrupt",
                    "marker_missing_indexed",
                    task,
                    diagnostic_value=diagnostic(
                        "marker_missing",
                        stage="marker_truth",
                        task_id=reference.task_id,
                        generation=reference.generation,
                        indexed=True,
                        task_projection=task.state.get("projection", "unobserved"),
                        active_claim=bool(task.claim_control.get("active_claim")),
                    ),
                )
            return _classification_result(
                cfg,
                reference,
                "corrupt",
                "marker_missing_unindexed",
                task,
                diagnostic_value=diagnostic(
                    "marker_missing",
                    stage="marker_truth",
                    task_id=reference.task_id,
                    generation=reference.generation,
                    indexed=False,
                    task_projection=task.state.get("projection", "unobserved"),
                    active_claim=bool(task.claim_control.get("active_claim")),
                ),
            )
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return _classification_result(cfg, reference, "corrupt", "marker_invalid", task, exception=exc)


def classify_ready_marker(
    cfg: object,
    reference: ReadyMarkerRef,
    *,
    read_only: bool = False,
    locked_task: TaskRecord | None = None,
    scan_dependencies: Callable[[TaskRecord], DependencyGate] | None = None,
    should_request_repair: bool = True,
    read_json_fn: Callable[[Path], dict[str, Any]] | None = None,
    load_task_fn: Callable[[Path, str], TaskRecord | None] | None = None,
    read_submission_state_fn: Callable[[object, str], str] | None = None,
    read_group_fn: Callable[[Path, str], dict[str, Any]] | None = None,
) -> ReadyClassificationResult:
    """Classify one advisory marker against authoritative Task and Submission truth.

    A supplied ``locked_task`` must be read under the Task lock, held throughout classification.
    """
    if reference.generation <= 0 or not reference.task_id:
        return _classification_result(cfg, reference, "corrupt", "marker_identity_invalid")
    read_json_record = read_json if read_json_fn is None else read_json_fn
    marker_path = routes.marker_path(cfg.shared_root, reference)
    marker: dict[str, Any] | ReadyClassificationResult | None = None
    last_read_exception: BaseException | None = None
    for attempt in range(_READY_MARKER_READ_ATTEMPTS):
        try:
            envelope = read_json_record(marker_path)
            marker = envelope["ready_marker"]
            if not isinstance(marker, dict):
                raise TypeError("ready marker envelope is invalid")
            break
        except FileNotFoundError:
            if attempt + 1 < _READY_MARKER_READ_ATTEMPTS:
                time.sleep(_READY_MARKER_RETRY_DELAY_SECONDS)
                continue
            if read_only:
                return _classification_result(cfg, reference, "temporarily_unavailable", "marker_unavailable")
            marker = _recheck_missing_ready_marker(cfg, reference)
            if isinstance(marker, ReadyClassificationResult):
                return marker
            break
        except OSError as exc:
            last_read_exception = exc
            if attempt + 1 < _READY_MARKER_READ_ATTEMPTS:
                time.sleep(_READY_MARKER_RETRY_DELAY_SECONDS)
                continue
            return _classification_result(
                cfg,
                reference,
                "temporarily_unavailable",
                "marker_unavailable",
                diagnostic_value=diagnostic(
                    "marker_unavailable",
                    stage="marker_read",
                    task_id=reference.task_id,
                    generation=reference.generation,
                    **exception_fields(last_read_exception),
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            return _classification_result(
                cfg,
                reference,
                "corrupt",
                "marker_invalid",
                diagnostic_value=diagnostic(
                    "record_invalid",
                    object="marker",
                    stage="marker_parse",
                    issue_code="marker_invalid",
                    **({"task_id": reference.task_id} if reference.task_id else {}),
                    **({"generation": reference.generation} if reference.generation >= 0 else {}),
                    **exception_fields(exc),
                ),
            )
    if marker is None:
        return _classification_result(cfg, reference, "temporarily_unavailable", "marker_unavailable")
    try:
        common = {
            "schema_version",
            "task_id",
            "generation",
            "source_transition",
            "source_revision",
            "target_revision",
            "queue_scope",
            "home_machine",
            "group_name",
            "submission_operation_id",
            "created_at",
        }
        is_gpu = set(marker) == common | {"lane", "requested_gpus"} and marker.get("lane") == "gpu"
        is_cpu = set(marker) == common | {"lane", "requested_cpus"} and marker.get("lane") == "cpu"
        if not (is_gpu or is_cpu) or marker["schema_version"] != state.READY_PROTOCOL_VERSION:
            raise ValueError("ready marker schema is invalid.")
        if (
            marker["task_id"] != reference.task_id
            or marker["generation"] != reference.generation
            or marker["queue_scope"] != reference.queue_scope
            or marker["home_machine"] != reference.home_machine
        ):
            raise LookupError("ready marker identity is inconsistent.")
    except LookupError:
        expected_identity = {
            "task_id": reference.task_id,
            "generation": reference.generation,
            "queue_scope": reference.queue_scope,
            "home_machine": reference.home_machine,
        }
        mismatch_fields = [key for key, expected in expected_identity.items() if marker.get(key) != expected]
        identity_fields: dict[str, Any] = {}
        for key in mismatch_fields:
            identity_fields[f"expected_{key}"] = expected_identity[key]
            observed = marker.get(key)
            if key == "task_id" and isinstance(observed, str):
                safe_task_id = safe_identifier(observed)
                if safe_task_id != "unobserved":
                    identity_fields["observed_task_id"] = safe_task_id
            elif key == "generation" and type(observed) is int and observed >= 0:
                identity_fields["observed_generation"] = observed
            elif key == "queue_scope" and observed in {"home", "shared"}:
                identity_fields["observed_queue_scope"] = observed
            elif key == "home_machine" and isinstance(observed, str) and observed:
                safe_home_machine = safe_identifier(observed)
                if safe_home_machine != "unobserved":
                    identity_fields["observed_home_machine"] = safe_home_machine
        return _classification_result(
            cfg,
            reference,
            "corrupt",
            "marker_invalid",
            diagnostic_value=diagnostic(
                "identity_mismatch",
                stage="marker_identity",
                task_id=reference.task_id,
                generation=reference.generation,
                mismatch_fields=mismatch_fields,
                **identity_fields,
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return _classification_result(cfg, reference, "corrupt", "marker_invalid", marker=marker, exception=exc)
    task_file = task_path(cfg.shared_root, reference.task_id)
    if not task_file.exists():
        return _classification_result(cfg, reference, "permanently_stale", "task_missing")
    if locked_task is None:
        try:
            if load_task_fn is not None:
                loaded_task = load_task_fn(cfg.shared_root, reference.task_id)
                if loaded_task is None:
                    return _classification_result(cfg, reference, "corrupt", "task_invalid")
                task = loaded_task
            else:
                task = TaskRecord.from_dict(read_json_record(task_file))
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return _classification_result(cfg, reference, "corrupt", "task_invalid", exception=exc)
    else:
        if locked_task.task_id != reference.task_id:
            return _classification_result(cfg, reference, "corrupt", "task_invalid")
        task = locked_task
    if _is_ready_publication_pending(cfg, reference, task, read_json_fn=read_json_fn):
        return _classification_result(cfg, reference, "temporarily_unavailable", "marker_publication_pending", task)
    if _publication_commit_pending(cfg, reference, task, read_json_fn=read_json_fn):
        if read_only:
            return _classification_result(cfg, reference, "temporarily_unavailable", "marker_publication_pending", task)
        try:
            if not commit_ready_publication(cfg, task):
                return _classification_result(
                    cfg, reference, "temporarily_unavailable", "marker_publication_pending", task
                )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            return _classification_result(
                cfg,
                reference,
                "temporarily_unavailable",
                "publication_commit_pending",
                task,
                diagnostic_value=diagnostic(
                    "record_invalid",
                    object="marker",
                    stage="marker_truth",
                    issue_code="publication_commit_pending",
                    task_id=reference.task_id,
                    generation=reference.generation,
                    **exception_fields(exc),
                ),
            )
    if reference.generation != task.ready_generation:
        return _classification_result(cfg, reference, "permanently_stale", "generation_superseded", task)
    if reference.queue_scope != task.placement_runtime.get(
        "queue_scope"
    ) or reference.home_machine != task.placement_policy.get("home_machine"):
        return _classification_result(cfg, reference, "corrupt", "route_mismatch", task, marker=marker)
    if task.state.get("projection") != "queued" or task.claim_control.get("active_claim"):
        return _classification_result(cfg, reference, "permanently_stale", "task_not_queued", task)
    if (
        task.control.get("cleanup_operation_id")
        or task.control.get("cleanup_state")
        or task.control.get("cancellation_requested_at")
    ):
        return _classification_result(cfg, reference, "permanently_stale", "task_controlled", task)
    operation_id = task.submission_operation_id
    if not operation_id:
        return _classification_result(cfg, reference, "corrupt", "submission_identity_missing", task)
    try:
        if read_submission_state_fn is not None:
            submission_state = read_submission_state_fn(cfg, operation_id)
        else:
            submission_state = read_submission_state(cfg, operation_id, should_request_repair=should_request_repair)
    except FileNotFoundError:
        return _classification_result(cfg, reference, "corrupt", "submission_missing", task)
    except SubmissionControlUnavailable as exc:
        return _classification_result(
            cfg,
            reference,
            "temporarily_unavailable",
            "submission_control_unavailable",
            task,
            exception=exc,
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return _classification_result(cfg, reference, "corrupt", "submission_invalid", task, exception=exc)
    if submission_state in {"preparing", "committing", "blocked"}:
        return _classification_result(cfg, reference, "temporarily_unavailable", f"submission_{submission_state}", task)
    if submission_state == "aborted":
        return _classification_result(cfg, reference, "permanently_stale", "submission_aborted", task)
    if submission_state != "committed":
        return _classification_result(cfg, reference, "corrupt", "submission_state_invalid", task)
    if task.group_name:
        try:
            if read_group_fn is not None:
                group = read_group_fn(cfg.shared_root, task.group_name)["group"]
            else:
                group = read_group(cfg.shared_root, task.group_name, should_request_repair=should_request_repair)[
                    "group"
                ]
        except FileNotFoundError:
            return _classification_result(cfg, reference, "corrupt", "group_missing", task)
        except (GroupNotPublished, GroupPublicationUnavailable) as exc:
            return _classification_result(
                cfg,
                reference,
                "temporarily_unavailable",
                "group_publication_unavailable",
                task,
                exception=exc,
            )
        except (KeyError, OSError, TypeError, ValueError) as exc:
            return _classification_result(cfg, reference, "corrupt", "group_invalid", task, exception=exc)
        if group.get("dispatch_state") != "active":
            return _classification_result(cfg, reference, "temporarily_unavailable", "group_paused", task)
    try:
        gate = dependency_gate(cfg, task) if scan_dependencies is None else scan_dependencies(task)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return _classification_result(cfg, reference, "corrupt", "dependency_invalid", task, exception=exc)
    if gate.state == "invalid":
        return _classification_result(cfg, reference, "corrupt", "dependency_invalid", task)
    if gate.state != "ready":
        return _classification_result(cfg, reference, "temporarily_unavailable", f"dependency_{gate.state}", task)
    return _classification_result(cfg, reference, "claimable", "eligible_truth", task)


def batch_stage_new_tasks(
    cfg: object,
    tasks: list[TaskRecord],
    *,
    source_transition: str = "submission_stage",
) -> None:
    """Stage new Tasks, ready markers, group members, and route partitions in one batch per route.

    Caller must hold the applicable Group and Task locks. Acquires sorted
    ``ready_locks`` strictly below Task locks, stages reservations/markers/Tasks
    before exposing slots in ``partition.json``, and emits one activation
    transaction across the batch.
    """
    if not tasks:
        return
    state.assert_ready_writer_compatible(cfg)
    validate_project_format(cfg)
    root = cfg.shared_root

    # Clean up any orphaned generation-1 reservation from an earlier crash before Task truth existed.
    for task in tasks:
        if routes.reservation_path(root, task.task_id, 1).exists():
            discard_ready_generation(cfg, task.task_id, 1)

    # Cache primary-demand classification per (group_name, queue_scope, home_machine).
    primary_cache: dict[tuple[str | None, str, str], bool] = {}

    def _task_is_primary(task: TaskRecord) -> bool:
        key = (task.group_name, task.placement_runtime["queue_scope"], task.placement_policy["home_machine"])
        cached = primary_cache.get(key)
        if cached is None:
            cached = _has_primary_ready_demand(cfg, task)
            primary_cache[key] = cached
        return cached

    tasks_by_route: dict[tuple[ReadyScope, str], list[TaskRecord]] = {}
    for task in tasks:
        route_pair: tuple[ReadyScope, str] = (
            task.placement_runtime["queue_scope"],
            task.placement_policy["home_machine"],
        )
        tasks_by_route.setdefault(route_pair, []).append(task)

    route_pairs = sorted(tasks_by_route, key=lambda pair: routes.route_key(pair[0], pair[1]))
    locks = []
    staged_cleanup_paths: list[Path] = []
    published_group_members: list[tuple[str, str, int]] = []
    written_task_paths: list[Path] = []
    try:
        allocators: dict[str, tuple[Path, dict[str, Any]]] = {}
        original_allocators: dict[str, dict[str, Any]] = {}
        for scope, home_machine in route_pairs:
            route = routes.route_key(scope, home_machine)
            lock = exclusive(shared_paths(root)["ready_locks"] / f"{route}.lock")
            lock.__enter__()
            locks.append(lock)
            allocator_file, allocator = routes.load_or_create_allocator_under_lock(root, route)
            routes.ensure_primary_lane_revisions(allocator["ready_allocator"])
            allocators[route] = (allocator_file, allocator)
            original_allocators[route] = {
                "ready_allocator": {
                    **allocator["ready_allocator"],
                    "primary_lane_revisions": dict(allocator["ready_allocator"].get("primary_lane_revisions", {})),
                }
            }

        now = utc_now()
        refs_by_task: dict[str, ReadyMarkerRef] = {}
        dirty_partitions: dict[Path, dict[str, Any]] = {}
        pending_catalog_partitions: list[tuple[str, str]] = []
        primary_routes_lanes: dict[str, set[str]] = {}
        primary_tasks: list[TaskRecord] = []

        for scope, home_machine in route_pairs:
            route = routes.route_key(scope, home_machine)
            _allocator_file, allocator = allocators[route]
            control = allocator["ready_allocator"]
            partition = control["current_partition"]
            partition_record: dict[str, Any] | None = None
            partition_file: Path | None = None
            if partition is not None:
                candidate_path = routes.partition_record_path(root, scope, home_machine, partition)
                if candidate_path.exists():
                    partition_file = candidate_path
                    partition_record = read_json(candidate_path)

            tentative_catalog_page = control["current_catalog_page"]
            tentative_catalog_path = routes.catalog_path(root, route, tentative_catalog_page)
            tentative_catalog_len = (
                len(read_json(tentative_catalog_path)["ready_catalog"]["partitions"])
                if tentative_catalog_path.exists()
                else 0
            )

            for task in tasks_by_route[(scope, home_machine)]:
                generation = 1
                reservation = routes.reservation_path(root, task.task_id, generation)
                if reservation.exists():
                    raise RuntimeError(
                        f"ready generation {task.task_id}.{generation} already has an in-progress writer."
                    )
                if (
                    partition_record is None
                    or partition_record["ready_partition"].get("sealed")
                    or len(partition_record["ready_partition"]["slots"]) >= routes.READY_PARTITION_SLOTS
                ):
                    partition = f"{control['next_partition']:016d}"
                    control["next_partition"] += 1
                    control["current_partition"] = partition
                    partition_file = routes.partition_record_path(root, scope, home_machine, partition)
                    if tentative_catalog_len >= routes.READY_CATALOG_PAGE_SIZE:
                        tentative_catalog_page += 1
                        tentative_catalog_len = 0
                    catalog_page = tentative_catalog_page
                    tentative_catalog_len += 1
                    pending_catalog_partitions.append((route, partition))
                    partition_record = {
                        "ready_partition": {
                            "schema_version": state.READY_PROTOCOL_VERSION,
                            "route": route,
                            "partition": partition,
                            "slots": [],
                            "sealed": False,
                            "successor": None,
                            "revision": 1,
                            "catalog_page": catalog_page,
                        }
                    }
                else:
                    catalog_page = partition_record["ready_partition"]["catalog_page"]
                marker_name = f"{task.task_id}.{generation}.json"
                partition_record["ready_partition"]["slots"].append(marker_name)
                if len(partition_record["ready_partition"]["slots"]) >= routes.READY_PARTITION_SLOTS:
                    partition_record["ready_partition"]["sealed"] = True
                partition_record["ready_partition"]["revision"] += 1
                assert partition_file is not None
                dirty_partitions[partition_file] = partition_record
                ref = ReadyMarkerRef(
                    task.task_id, generation, scope, home_machine, partition, catalog_page, marker_name
                )
                refs_by_task[task.task_id] = ref
                if _task_is_primary(task):
                    primary_tasks.append(task)
                    primary_routes_lanes.setdefault(route, set()).add(task.spec.lane)

        # Stage reservations and markers with batched directory fsync before group_ready_member
        # publication and before exposing slots in partition.json.
        with DirectorySyncBatch() as stage_batch:
            for task in tasks:
                ref = refs_by_task[task.task_id]
                res_path = routes.reservation_path(root, task.task_id, ref.generation)
                atomic_replace(
                    res_path,
                    {
                        "ready_reservation": {
                            "schema_version": state.READY_PROTOCOL_VERSION,
                            "task_id": task.task_id,
                            "generation": ref.generation,
                            "queue_scope": ref.queue_scope,
                            "home_machine": ref.home_machine,
                            "partition": ref.partition,
                            "catalog_page": ref.catalog_page,
                            "marker_name": ref.marker_name,
                            "publication_state": routes.READY_PUBLICATION_COMMITTED,
                            "publication_token": uuid.uuid4().hex,
                            "created_at": now,
                            "published_at": now,
                        }
                    },
                    dir_sync_batch=stage_batch,
                    verify_inode=False,
                )
                staged_cleanup_paths.append(res_path)
                marker_value: dict[str, Any] = {
                    "schema_version": state.READY_PROTOCOL_VERSION,
                    "task_id": task.task_id,
                    "generation": ref.generation,
                    "source_transition": source_transition,
                    "source_revision": task.meta["revision"],
                    "target_revision": task.meta["revision"],
                    "queue_scope": ref.queue_scope,
                    "home_machine": ref.home_machine,
                    "group_name": task.group_name,
                    "submission_operation_id": task.submission_operation_id,
                    "created_at": now,
                }
                if task.spec.is_cpu_only:
                    marker_value.update({"lane": "cpu", "requested_cpus": task.spec.requested_cpus})
                else:
                    marker_value.update({"lane": "gpu", "requested_gpus": task.spec.requested_gpus})
                m_path = routes.marker_path(root, ref)
                atomic_replace(m_path, {"ready_marker": marker_value}, dir_sync_batch=stage_batch, verify_inode=False)
                staged_cleanup_paths.append(m_path)

        # Publish group-ready-members before writing Task truth so ReadyMemberPublicationError
        # aborts cleanly without leaving Task truth or exposed partition slots behind.
        for task in tasks:
            ref = refs_by_task[task.task_id]
            publish_group_ready_member(cfg, task, ref)
            if task.group_name:
                published_group_members.append((task.group_name, task.task_id, ref.generation))

        # Stage authoritative Task truth once per Task before exposing partition slots.
        from .. import tasks as tasks_runtime

        phase_now = tasks_runtime.utc_now()
        with DirectorySyncBatch() as task_batch:
            for task in tasks:
                task.ready_generation = 1
                task.state["phase_changed_at"] = phase_now
                value = task.to_dict()
                value["task"]["state"] = {**task.state, "phase_changed_at": phase_now}
                t_path = task_path(root, task.task_id)
                atomic_replace(t_path, value, dir_sync_batch=task_batch, verify_inode=False)
                written_task_paths.append(t_path)
        staged_cleanup_paths.clear()
        published_group_members.clear()
        written_task_paths.clear()

        # Publish route partitions, catalog pages, primary candidates, and allocator watermarks
        # under one activation. Persist allocated next_partition/current_partition before writing
        # partition.json/catalog pages so a crash or failure can never reuse and overwrite a
        # published partition ID; defer only primary_state="active" and primary_lane_revisions
        # until primary_candidates finishes.
        with project_activation_transaction(cfg, "ready_route_update"):
            with DirectorySyncBatch() as pre_alloc_batch:
                for scope, home_machine in route_pairs:
                    route = routes.route_key(scope, home_machine)
                    allocator_file, allocator = allocators[route]
                    allocated_control = allocator["ready_allocator"]
                    pre_control = {
                        **original_allocators[route]["ready_allocator"],
                        "next_partition": allocated_control["next_partition"],
                        "current_partition": allocated_control["current_partition"],
                    }
                    if route in primary_routes_lanes:
                        pre_control["primary_state"] = "updating"
                    atomic_replace(
                        allocator_file,
                        {"ready_allocator": pre_control},
                        dir_sync_batch=pre_alloc_batch,
                        verify_inode=False,
                    )
            try:
                with DirectorySyncBatch() as part_batch:
                    for part_path, part_record in dirty_partitions.items():
                        atomic_replace(part_path, part_record, dir_sync_batch=part_batch, verify_inode=False)
                for route, new_partition in pending_catalog_partitions:
                    _allocator_file, allocator = allocators[route]
                    routes._append_catalog_partition(root, route, allocator, new_partition)
                if primary_tasks:
                    with primary_candidates.projection_lock(cfg):
                        for task in primary_tasks:
                            primary_candidates.sync_task_candidate_under_lock(cfg, task, refs_by_task[task.task_id])
            except BaseException:
                for route in sorted(primary_routes_lanes):
                    allocator_file, allocator = allocators[route]
                    allocated_control = allocator["ready_allocator"]
                    degraded = {
                        "ready_allocator": {
                            **original_allocators[route]["ready_allocator"],
                            "next_partition": allocated_control["next_partition"],
                            "current_partition": allocated_control["current_partition"],
                            "current_catalog_page": allocated_control.get(
                                "current_catalog_page",
                                original_allocators[route]["ready_allocator"].get("current_catalog_page"),
                            ),
                            "primary_state": "degraded",
                        }
                    }
                    atomic_replace(allocator_file, degraded, verify_inode=False)
                raise
            else:
                with DirectorySyncBatch() as alloc_batch:
                    for scope, home_machine in route_pairs:
                        route = routes.route_key(scope, home_machine)
                        allocator_file, allocator = allocators[route]
                        control = allocator["ready_allocator"]
                        control["revision"] += 1
                        if route in primary_routes_lanes:
                            control["primary_revision"] = control.get("primary_revision", control["revision"]) + 1
                            routes.ensure_primary_lane_revisions(control)
                            for lane in sorted(primary_routes_lanes[route]):
                                control["primary_lane_revisions"][lane] += 1
                            control["primary_state"] = "active"
                        atomic_replace(allocator_file, allocator, dir_sync_batch=alloc_batch, verify_inode=False)
    except BaseException:
        for group_name, task_id, generation in reversed(published_group_members):
            try:
                retire_group_ready_member(cfg, group_name, task_id, generation)
            except (OSError, KeyError, TypeError, ValueError):
                pass
        cleanup_dirs = DirectorySyncBatch()
        for cleanup_path in (*written_task_paths, *staged_cleanup_paths):
            try:
                if cleanup_path.exists():
                    check_mutation_fence(cleanup_path)
                    cleanup_path.unlink(missing_ok=True)
                    cleanup_dirs.add(cleanup_path.parent)
            except OSError:
                pass
        try:
            cleanup_dirs.flush()
        except OSError:
            pass
        raise
    finally:
        for lock in reversed(locks):
            lock.__exit__(None, None, None)


def task_should_have_ready_marker(task: TaskRecord) -> bool:
    return (
        task.state.get("projection") == "queued"
        and not task.claim_control.get("active_claim")
        and not task.control.get("cleanup_operation_id")
        and not task.control.get("cleanup_state")
        and not task.control.get("cancellation_requested_at")
    )
