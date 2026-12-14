"""Bounded version-1 records for machine-local Project I/O isolation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from ....runtime.store import require_json_size
from ...progress_transport import progress_projection
from ..scheduling.stalls import SCAN_OPERATIONS, ScanYield
from . import quiescence, scheduler
from .fields import _require_exact_keys, _require_identifier, _require_nonnegative_int, _require_text

RESERVATION_RECONCILE_RELEASE_REASONS = frozenset({"task_missing", "claim_missing", "lease_expired_before_launch"})

PROJECT_IO_PROTOCOL_VERSION = 1
PROJECT_IO_CAPACITY = 4
PROJECT_IO_SUPPORTED_HANG_LIMIT = 2
PROJECT_IO_MAX_RECORD_BYTES = 65_536
PROJECT_IO_MAX_RESOLVED_RECORDS = 256
PROJECT_IO_MAX_RESOLVED_BYTES = 8 * 1024 * 1024
PROJECT_IO_OVERDUE_SECONDS = 10.0
PROJECT_IO_STOP_GRACE_SECONDS = 2.0
IDLE_DECISION_GUARD_PROJECT_ID = "@idle-decision"

PROJECT_IO_OPERATIONS = frozenset(
    {
        "validate_binding",
        "upgrade_service",
        "submission_control_service",
        "observation_service",
        "group_service_probe",
        "group_service_advance",
        "progress_projection",
        "legacy_capture_read",
        "legacy_capture_scan",
        "recovery_source_hold",
        "recovery_admission",
        "recovery_source_release",
        "recovery_group_authority",
        "recovery_capture_transition",
        "scheduler_observe",
        "scheduler_primary_probe",
        "scheduler_verify_primary_emptiness",
        *quiescence.OPERATIONS,
        "idle_decision_guard",
        "scheduler_claim",
        "scheduler_launch_authorize",
        "scheduler_reservation_reconcile",
        "scheduler_due_offer",  # QQTOOLS-COMPAT-0037: L1 v1.4.6-controller worker no-op
        "scheduler_ready_index_build",
        "maintenance_descriptor_advance",
        "maintenance_flush_event",
        "machine_snapshot_publish",
        "registration_renew",
        "activation_observe",
        "activation_consumer_register",
        "activation_consumer_ack",
        "activation_consumer_retire",
        "scheduling_readiness_publish",
        "authority_service",
        "authority_renewal",
        "authority_orphan_recovery",
        "authority_termination_commit",
        "authority_terminal_observe",
        "authority_terminal_publish",
        "authority_running_publish",
    }
)
PROJECT_IO_RESULT_STATUSES = frozenset({"completed", "retryable_error", "outcome_unknown", "fenced"})
PROJECT_IO_PROCESS_STATES = frozenset({"running", "stop_targeted", "exit_unverified"})
PROJECT_IO_ENVELOPES = frozenset({"healthy", "degraded", "exceeded", "unknown"})

_HEX_ID = re.compile(r"^[0-9a-f]{32}$")
_EVENT_ID = re.compile(r"^(?:[0-9a-f]{16}|[0-9a-f]{32})$")
_SHA256_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_RUNTIME_ID = re.compile(r"^[0-9a-f]{64}$")
_EXCEPTION_TYPE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,95}$")
_REQUEST_FIELDS = frozenset(
    {
        "protocol_version",
        "runtime_id",
        "executor_epoch",
        "request_id",
        "operation_kind",
        "project_id",
        "canonical_shared_root",
        "registration_generation",
        "registry_revision",
        "source_revisions",
        "provisional_offer_id",
        "prepared_at",
        "parameters",
    }
)

JSONScalar = str | int | float | bool | None

_OFFER_FIELDS = frozenset(
    {
        "offer_id",
        "acquisition_id",
        "reservation_id",
        "executor_epoch",
        "request_id",
        "project_id",
        "shared_root",
        "registration_generation",
        "task_id",
        "attempt_id",
        "attempt_number",
        "fencing_token",
        "lane",
        "gpu_ids",
        "cpu_slots",
        "group_name",
        "group_dispatch_epoch",
        "group_worker_set_epoch",
        "worker_state_epoch",
        "worker_scheduling_role",
        "gpu_limit_gpus",
        "admitted_as_borrow",
    }
)
_OBSERVATION_REASONS = frozenset(
    {
        "candidate_ready",
        "no_candidate",
        "ready_index_inactive",
        "ready_v3_dirty",
        "no_free_capacity",
        "candidate_unresolved",
        "slice_exhausted",
    }
)
_CLAIM_REASONS = frozenset(
    {
        "attempt_logs_unverified",
        "candidate_stale",
        "task_changed",
        "ready_changed",
        "dependency_not_ready",
        "group_changed",
        "admission_role_changed",
        "borrow_admission_unavailable",
        "offer_mismatch",
        "scheduling_model_mismatch",
        "gather_non_target",
        "gather_changed",
        "held_by_gather",
        "gather_unresolved",
        "candidate_invalid",
    }
)
_LAUNCH_AUTHORIZATION_DENIAL_REASONS = frozenset(
    {
        "claim_not_current",
        "attempt_not_current",
        "cleanup_pending",
        "cancellation_pending",
        "group_gate_closed",
        "authority_unavailable",
        "clock_unhealthy",
        "reservation_unavailable",
    }
)
_AUTHORITY_SERVICE_OUTCOMES = frozenset({"observed_current", "observed_stale"})
_AUTHORITY_SERVICE_REASONS = frozenset(
    {
        "task_changed",
        "attempt_changed",
        "reservation_changed",
        "process_changed",
        "termination_pending",
        "attempt_not_running",
        "binding_fence",
        "renewal_plan_expired",
    }
)
_AUTHORITY_RENEWAL_OUTCOMES = frozenset({"renewed", "not_required", "observed_stale", "termination_requested"})
_AUTHORITY_ORPHAN_RECOVERY_OUTCOMES = frozenset({"recovered", "already_recovered", "stale"})
_PROJECT_IO_TERMINAL_PHASES = frozenset({"succeeded", "failed", "cancelled"})
_PROJECT_IO_TERMINAL_MODES = frozenset({"active", "detached_orphan"})
_PROJECT_IO_STALE_REASONS = frozenset(
    {
        "task_missing",
        "attempt_missing",
        "task_identity_mismatch",
        "attempt_identity_mismatch",
        "claim_not_current",
        "reservation_mismatch",
        "process_identity_mismatch",
        "task_phase_mismatch",
        "attempt_phase_mismatch",
        "decision_conflict",
        "source_revision_mismatch",
        "terminal_conflict",
        "binding_fence",
        "executor_epoch_fence",
        "recovery_clock_unhealthy",
        "recovery_process_not_alive",
        "recovery_worker_state_invalid",
        "recovery_termination_blocked",
        "recovery_reservation_mismatch",
        "recovery_identity_mismatch",
        "recovery_target_mismatch",
    }
)


def authority_terminal_transition_digest(
    *,
    mode: str,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    machine_name: str,
    reservation_id: str | None,
    process_identity: Mapping[str, Any],
    phase: str,
    reason: str,
    exit_code: int | None,
    termination_result: str | None,
) -> str:
    """Hash the exact semantic terminal transition in canonical JSON form."""
    semantic_fields = {
        "mode": mode,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_number,
        "fencing_token": fencing_token,
        "machine_name": machine_name,
        "reservation_id": reservation_id,
        "process_identity": dict(process_identity),
        "phase": phase,
        "reason": reason,
        "exit_code": exit_code,
        "termination_result": termination_result,
    }
    encoded = json.dumps(
        semantic_fields,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_json(item) for item in value)
    return value


def _json_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _json_copy(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_copy(item) for item in value]
    return value


def _require_record_size(
    value: dict[str, Any],
    record_type: str,
    *,
    max_bytes: int = PROJECT_IO_MAX_RECORD_BYTES,
) -> None:
    try:
        require_json_size(value, max_bytes=max_bytes, record_type=record_type)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{record_type} exceeds its encoded JSON limit or is not JSON data.") from exc


def _require_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object.")
    return value


def _require_envelope(value: object, envelope: str, label: str) -> Mapping[str, Any]:
    record = _require_mapping(value, label)
    if set(record) != {envelope}:
        raise ValueError(f"{label} must contain only the {envelope!r} envelope.")
    return _require_mapping(record[envelope], f"{label}.{envelope}")


def _require_timestamp(value: object, label: str) -> str:
    text = _require_text(value, label, maximum=40)
    try:
        parsed = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError as exc:
        raise ValueError(f"{label} must be an ISO-8601 timestamp.") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError(f"{label} must use UTC.")
    return text


def _validate_supervised_process_identity(value: object, label: str) -> dict[str, int | None]:
    process_identity = dict(_require_mapping(value, label))
    _require_exact_keys(
        process_identity,
        frozenset(
            {
                "wrapper_pid",
                "wrapper_start_time_ticks",
                "process_group_id",
                "process_group_start_time_ticks",
            }
        ),
        label,
    )
    for field, item in process_identity.items():
        if item is not None:
            process_identity[field] = _require_nonnegative_int(
                item, f"{label}.{field}", positive=field in {"wrapper_pid", "process_group_id"}
            )
    return process_identity


def _validate_claim_identity(value: object) -> dict[str, Any]:
    identity = dict(_require_mapping(value, "claim_identity"))
    _require_exact_keys(
        identity,
        frozenset({"task_id", "attempt_id", "attempt_number", "fencing_token", "reservation_id"}),
        "claim_identity",
    )
    for field in ("task_id", "attempt_id", "reservation_id"):
        identity[field] = _require_identifier(identity[field], f"claim_identity.{field}")
    identity["attempt_number"] = _require_nonnegative_int(
        identity["attempt_number"], "claim_identity.attempt_number", positive=True
    )
    identity["fencing_token"] = _require_nonnegative_int(
        identity["fencing_token"], "claim_identity.fencing_token", positive=True
    )
    if identity["attempt_id"] != f"{identity['task_id']}-attempt-{identity['attempt_number']}":
        raise ValueError("claim_identity attempt identity is inconsistent.")
    return identity


def _validate_reservation_identity(value: object) -> dict[str, Any]:
    identity = dict(_require_mapping(value, "reservation_identity"))
    fields = frozenset(
        {
            "reservation_id",
            "acquisition_id",
            "project_id",
            "task_id",
            "attempt_id",
            "fencing_token",
            "gpu_ids",
            "cpu_slots",
            "shared_root",
            "registration_generation",
            "executor_epoch",
            "executor_request_id",
        }
    )
    _require_exact_keys(identity, fields, "reservation_identity")
    for field in ("reservation_id", "acquisition_id", "project_id", "task_id", "attempt_id"):
        identity[field] = _require_identifier(identity[field], f"reservation_identity.{field}")
    identity["fencing_token"] = _require_nonnegative_int(
        identity["fencing_token"], "reservation_identity.fencing_token", positive=True
    )
    gpu_ids = identity["gpu_ids"]
    cpu_slots = identity["cpu_slots"]
    if gpu_ids is not None:
        if (
            not isinstance(gpu_ids, list | tuple)
            or not gpu_ids
            or any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in gpu_ids)
            or len(set(gpu_ids)) != len(gpu_ids)
            or cpu_slots is not None
        ):
            raise ValueError("reservation_identity GPU resources are invalid.")
        identity["gpu_ids"] = list(gpu_ids)
    else:
        identity["cpu_slots"] = _require_nonnegative_int(cpu_slots, "reservation_identity.cpu_slots", positive=True)
    shared_root = identity["shared_root"]
    if not isinstance(shared_root, str) or not shared_root or len(shared_root) > 4096:
        raise ValueError("reservation_identity.shared_root is invalid.")
    owner_fields = ("registration_generation", "executor_epoch", "executor_request_id")
    owner_values = tuple(identity[field] for field in owner_fields)
    if any(value is None for value in owner_values):
        if not all(value is None for value in owner_values):
            raise ValueError("reservation_identity executor owner is incomplete.")
    else:
        for field in owner_fields:
            identity[field] = _require_identifier(identity[field], f"reservation_identity.{field}")
    return identity


def _validate_ranked_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    kind = candidate.get("kind")
    if kind not in {"ready_v3_bucket_entry", "active_gather_target"}:
        raise ValueError("ranked scheduler candidate kind is invalid.")
    base_required = {
        "scheduling_model",
        "kind",
        "task_id",
        "task_revision",
        "ready_generation",
        "queue_rank",
        "group_name",
        "admission_role",
        "lane",
        "requested_gpus",
        "requested_cpus",
        "attempt_number",
        "attempt_id",
        "fencing_token",
    }
    kind_required = (
        {"bucket_key", "bucket_revision"} if kind == "ready_v3_bucket_entry" else {"gather_id", "gather_generation"}
    )
    optional_group = {
        "group_revision",
        "group_dispatch_epoch",
        "group_worker_set_epoch",
        "worker_state_epoch",
        "worker_scheduling_role",
        "gpu_limit_gpus",
    }
    allowed = base_required | kind_required | optional_group
    if not (base_required | kind_required).issubset(candidate) or not set(candidate).issubset(allowed):
        raise ValueError("ranked scheduler candidate has missing or unknown fields.")
    candidate["task_id"] = _require_identifier(candidate["task_id"], "candidate.task_id")
    candidate["attempt_id"] = _require_identifier(candidate["attempt_id"], "candidate.attempt_id")
    if candidate["lane"] not in {"gpu", "cpu"}:
        raise ValueError("candidate.lane is invalid.")
    if candidate["admission_role"] not in {"primary", "borrow"}:
        raise ValueError("candidate.admission_role is invalid.")
    if type(candidate["queue_rank"]) is not int:
        raise ValueError("candidate.queue_rank must be an integer.")
    for field in ("task_revision", "ready_generation", "attempt_number", "fencing_token"):
        candidate[field] = _require_nonnegative_int(
            candidate[field],
            f"candidate.{field}",
            positive=field in {"ready_generation", "attempt_number", "fencing_token"},
        )
    for field in ("requested_gpus", "requested_cpus"):
        candidate[field] = _require_nonnegative_int(candidate[field], f"candidate.{field}")
    if (candidate["lane"] == "gpu") != (candidate["requested_cpus"] == 0):
        raise ValueError("candidate resource counts do not match its lane.")
    if (candidate["lane"] == "cpu") != (candidate["requested_gpus"] == 0):
        raise ValueError("candidate resource counts do not match its lane.")
    if kind == "ready_v3_bucket_entry":
        if not isinstance(candidate["bucket_key"], str) or not candidate["bucket_key"]:
            raise ValueError("candidate.bucket_key must be a non-empty string.")
        candidate["bucket_revision"] = _require_nonnegative_int(
            candidate["bucket_revision"], "candidate.bucket_revision"
        )
    else:
        if not isinstance(candidate["gather_id"], str) or not candidate["gather_id"]:
            raise ValueError("candidate.gather_id must be a non-empty string.")
        candidate["gather_generation"] = _require_nonnegative_int(
            candidate["gather_generation"], "candidate.gather_generation", positive=True
        )
    if candidate["attempt_id"] != f"{candidate['task_id']}-attempt-{candidate['attempt_number']}":
        raise ValueError("candidate attempt identity is inconsistent.")
    if candidate["group_name"] is not None:
        candidate["group_name"] = _require_identifier(candidate["group_name"], "candidate.group_name")
        if "group_revision" in candidate:
            candidate["group_revision"] = _require_nonnegative_int(
                candidate["group_revision"], "candidate.group_revision"
            )
        epoch_fields = (
            "group_dispatch_epoch",
            "group_worker_set_epoch",
            "worker_state_epoch",
            "worker_scheduling_role",
        )
        present_epochs = [field for field in epoch_fields if field in candidate]
        if present_epochs and len(present_epochs) != len(epoch_fields):
            raise ValueError("grouped candidate must include complete group and worker epoch evidence.")
        if present_epochs:
            for int_field in ("group_dispatch_epoch", "group_worker_set_epoch", "worker_state_epoch"):
                candidate[int_field] = _require_nonnegative_int(candidate[int_field], f"candidate.{int_field}")
            role = candidate["worker_scheduling_role"]
            if role not in {"primary", "borrow"}:
                raise ValueError("candidate.worker_scheduling_role is invalid.")
            if candidate["admission_role"] == "borrow" and role != "borrow":
                raise ValueError("borrow candidate requires worker_scheduling_role='borrow'.")
            if candidate["admission_role"] == "primary" and role != "primary":
                raise ValueError("primary candidate requires worker_scheduling_role='primary'.")
        if "gpu_limit_gpus" in candidate and candidate["gpu_limit_gpus"] is not None:
            candidate["gpu_limit_gpus"] = _require_nonnegative_int(
                candidate["gpu_limit_gpus"], "candidate.gpu_limit_gpus"
            )
    else:
        if candidate["admission_role"] != "primary":
            raise ValueError("ungrouped candidate must use primary admission role.")
        unexpected = [field for field in optional_group if candidate.get(field) is not None]
        if unexpected:
            raise ValueError(f"ungrouped candidate must not include non-null group fields: {sorted(unexpected)}.")
    return candidate


def _validate_candidate(value: object) -> dict[str, Any]:
    candidate = dict(_require_mapping(value, "scheduler candidate"))
    if candidate.get("scheduling_model") != "ranked_queue_v1":
        raise ValueError("scheduler candidate must declare scheduling_model='ranked_queue_v1'.")
    return _validate_ranked_candidate(candidate)


def _request_fields(value: object) -> dict[str, Any]:
    payload = _require_mapping(value, "Project I/O request identity")
    _require_exact_keys(payload, _REQUEST_FIELDS, "Project I/O request identity")
    if type(payload["protocol_version"]) is not int or payload["protocol_version"] != PROJECT_IO_PROTOCOL_VERSION:
        raise ValueError("Project I/O protocol version is unsupported.")
    runtime_id = _require_text(payload["runtime_id"], "runtime_id", maximum=64)
    if not _RUNTIME_ID.fullmatch(runtime_id):
        raise ValueError("runtime_id must be a lowercase 64-character hexadecimal ID.")
    for name in ("executor_epoch", "request_id"):
        identifier = _require_text(payload[name], name, maximum=32)
        if not _HEX_ID.fullmatch(identifier):
            raise ValueError(f"{name} must be a lowercase 32-character hexadecimal ID.")
    operation_kind = payload["operation_kind"]
    if operation_kind not in PROJECT_IO_OPERATIONS:
        raise ValueError("operation_kind is not supported by this protocol version.")
    if operation_kind == "idle_decision_guard":
        if payload["project_id"] != IDLE_DECISION_GUARD_PROJECT_ID:
            raise ValueError("idle_decision_guard requires the reserved machine-scoped identity.")
        project_id = IDLE_DECISION_GUARD_PROJECT_ID
    else:
        project_id = _require_identifier(payload["project_id"], "project_id")
    canonical_root = _require_text(payload["canonical_shared_root"], "canonical_shared_root", maximum=4096)
    root_path = Path(canonical_root)
    # This parser runs in the controller for poll/status/replay. Canonicality
    # must therefore be checked lexically: Path.resolve() can enter a stalled
    # shared mount and defeat the isolation boundary this protocol establishes.
    if not root_path.is_absolute() or os.path.normpath(canonical_root) != canonical_root:
        raise ValueError("canonical_shared_root must already be absolute and normalized.")
    registration_generation = _require_identifier(payload["registration_generation"], "registration_generation")
    registry_revision = payload["registry_revision"]
    if type(registry_revision) is not int or registry_revision < 0:
        raise ValueError("registry_revision must be a nonnegative integer.")
    source_revisions = _require_mapping(payload["source_revisions"], "source_revisions")
    if len(source_revisions) > 16:
        raise ValueError("source_revisions contains too many entries.")
    revisions: dict[str, JSONScalar] = {}
    for key, revision in source_revisions.items():
        name = _require_identifier(key, "source_revisions key", maximum=64)
        if revision is None or type(revision) in {int, bool}:
            revisions[name] = revision
        elif type(revision) is float and math.isfinite(revision):
            revisions[name] = revision
        elif isinstance(revision, str) and len(revision) <= 128 and "\x00" not in revision:
            revisions[name] = revision
        else:
            raise ValueError("source_revisions values must be bounded JSON scalars.")
    offer_id = payload["provisional_offer_id"]
    if offer_id is not None:
        offer_id = _require_identifier(offer_id, "provisional_offer_id")
    prepared_at = _require_timestamp(payload["prepared_at"], "prepared_at")
    parameters = _request_parameters(operation_kind, payload["parameters"])
    if operation_kind == "authority_renewal":
        _require_exact_keys(
            revisions,
            frozenset({"task", "attempt_digest"}),
            "authority_renewal source_revisions",
        )
        revisions["task"] = _require_nonnegative_int(revisions["task"], "source_revisions.task")
        attempt_digest = revisions["attempt_digest"]
        if not isinstance(attempt_digest, str) or not _SHA256_DIGEST.fullmatch(attempt_digest):
            raise ValueError("source_revisions.attempt_digest is invalid.")
    elif operation_kind == "authority_orphan_recovery":
        _require_exact_keys(
            revisions,
            frozenset({"task", "attempt_digest"}),
            "authority_orphan_recovery source_revisions",
        )
        task_revision = revisions["task"]
        attempt_digest = revisions["attempt_digest"]
        # The first request is built from machine-local evidence and may bind
        # the shared source revision only after the worker acquires authority
        # locks. A populated pair remains a strict CAS for replay/tests.
        if task_revision is None and attempt_digest is None:
            pass
        else:
            revisions["task"] = _require_nonnegative_int(task_revision, "source_revisions.task")
            if not isinstance(attempt_digest, str) or not _SHA256_DIGEST.fullmatch(attempt_digest):
                raise ValueError("source_revisions.attempt_digest is invalid.")
    elif operation_kind == "authority_termination_commit":
        _validate_authority_source_revision_pair(
            revisions,
            "authority_termination_commit source_revisions",
        )
    elif operation_kind == "authority_terminal_observe":
        _require_exact_keys(revisions, frozenset(), "authority_terminal_observe source_revisions")
    elif operation_kind == "authority_terminal_publish":
        _validate_authority_source_revision_pair(
            revisions,
            "authority_terminal_publish source_revisions",
        )
    elif operation_kind == "authority_running_publish":
        _require_exact_keys(revisions, frozenset(), "authority_running_publish source_revisions")
    elif operation_kind in {"activation_consumer_retire", "scheduling_readiness_publish"}:
        _require_exact_keys(revisions, frozenset(), f"{operation_kind} source_revisions")
        if offer_id is not None:
            raise ValueError(f"{operation_kind} cannot name a provisional offer.")
    if operation_kind in {
        "upgrade_service",
        "submission_control_service",
        "observation_service",
        "group_service_probe",
        "group_service_advance",
        "legacy_capture_read",
        "legacy_capture_scan",
        "recovery_source_hold",
        "recovery_admission",
        "recovery_source_release",
        "recovery_group_authority",
        "recovery_capture_transition",
    }:
        _require_exact_keys(revisions, frozenset(), f"{operation_kind} source_revisions")
        if offer_id is not None:
            raise ValueError(f"{operation_kind} cannot name a provisional offer.")
    if operation_kind == "progress_projection":
        _require_exact_keys(revisions, frozenset(), "progress source_revisions")
        if offer_id is not None:
            raise ValueError("progress cannot name a provisional offer")
        parameters["projection"] = progress_projection(
            _json_copy(parameters["projection"]), parameters["context"], registration_generation
        )
    if operation_kind in {"scheduler_primary_probe", "scheduler_verify_primary_emptiness"}:
        _require_exact_keys(revisions, frozenset(), f"{operation_kind} source_revisions")
    if operation_kind in quiescence.OPERATIONS:
        quiescence.validate_source(operation_kind, revisions, offer_id)
    if operation_kind == "idle_decision_guard":
        _require_exact_keys(revisions, frozenset(), "idle_decision_guard source_revisions")
        if registration_generation != runtime_id or offer_id is not None:
            raise ValueError("idle_decision_guard has an invalid machine-scoped identity.")
    if operation_kind in {"group_service_probe", "group_service_advance"}:
        _require_exact_keys(revisions, frozenset(), f"{operation_kind} source_revisions")
        if offer_id is not None:
            raise ValueError("Group-service operation cannot name a provisional offer.")
    if operation_kind == "scheduler_claim":
        if offer_id != parameters["offer"]["offer_id"]:
            raise ValueError("provisional_offer_id differs from the claim offer.")
    elif operation_kind == "scheduler_launch_authorize":
        if offer_id != parameters["claim_identity"]["reservation_id"]:
            raise ValueError("provisional_offer_id differs from the launch reservation.")
    elif operation_kind == "scheduler_reservation_reconcile":
        _require_exact_keys(
            revisions,
            frozenset(),
            "scheduler_reservation_reconcile source_revisions",
        )
        identity = parameters["reservation_identity"]
        if identity["project_id"] != project_id or identity["shared_root"] != canonical_root:
            raise ValueError("reservation_identity differs from its request binding.")
        if offer_id is not None:
            raise ValueError("scheduler_reservation_reconcile cannot name a provisional offer.")
    elif operation_kind in scheduler.OPERATIONS:
        scheduler.validate_source(operation_kind, revisions, offer_id)
    elif operation_kind == "maintenance_descriptor_advance":
        _require_exact_keys(revisions, frozenset(), "maintenance_descriptor_advance source_revisions")
        if offer_id is not None:
            raise ValueError("maintenance_descriptor_advance cannot name a provisional offer.")
    elif operation_kind == "machine_snapshot_publish":
        if offer_id is not None:
            raise ValueError("machine_snapshot_publish cannot name a provisional offer.")
    elif offer_id is not None:
        raise ValueError("this operation cannot name a provisional offer.")
    return {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": runtime_id,
        "executor_epoch": payload["executor_epoch"],
        "request_id": payload["request_id"],
        "operation_kind": operation_kind,
        "project_id": project_id,
        "canonical_shared_root": canonical_root,
        "registration_generation": registration_generation,
        "registry_revision": registry_revision,
        "source_revisions": MappingProxyType(revisions),
        "provisional_offer_id": offer_id,
        "prepared_at": prepared_at,
        "parameters": _freeze_json(parameters),
    }


@dataclass(frozen=True, slots=True)
class ProjectIORequest:
    protocol_version: int
    runtime_id: str
    executor_epoch: str
    request_id: str
    operation_kind: str
    project_id: str
    canonical_shared_root: str
    registration_generation: str
    registry_revision: int
    source_revisions: Mapping[str, JSONScalar]
    provisional_offer_id: str | None
    prepared_at: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        normalized = _request_fields(
            {
                "protocol_version": self.protocol_version,
                "runtime_id": self.runtime_id,
                "executor_epoch": self.executor_epoch,
                "request_id": self.request_id,
                "operation_kind": self.operation_kind,
                "project_id": self.project_id,
                "canonical_shared_root": self.canonical_shared_root,
                "registration_generation": self.registration_generation,
                "registry_revision": self.registry_revision,
                "source_revisions": self.source_revisions,
                "provisional_offer_id": self.provisional_offer_id,
                "prepared_at": self.prepared_at,
                "parameters": self.parameters,
            }
        )
        for key, value in normalized.items():
            object.__setattr__(self, key, value)
        if self.operation_kind == "machine_snapshot_publish":
            parameters = self.parameters
            if any(
                item["project_id"] != self.project_id or item["machine_name"] not in {None, parameters["machine_name"]}
                for item in parameters["reservation_summaries"]
            ):
                raise ValueError("machine snapshot reservation summaries differ from their project binding.")
        _require_record_size({"project_io_request": self._payload()}, "project_io_request")

    def _payload(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "runtime_id": self.runtime_id,
            "executor_epoch": self.executor_epoch,
            "request_id": self.request_id,
            "operation_kind": self.operation_kind,
            "project_id": self.project_id,
            "canonical_shared_root": self.canonical_shared_root,
            "registration_generation": self.registration_generation,
            "registry_revision": self.registry_revision,
            "source_revisions": dict(self.source_revisions),
            "provisional_offer_id": self.provisional_offer_id,
            "prepared_at": self.prepared_at,
            "parameters": _json_copy(self.parameters),
        }

    def to_dict(self) -> dict[str, Any]:
        value = {"project_io_request": self._payload()}
        _require_record_size(value, "project_io_request")
        return value

    @classmethod
    def from_dict(cls, value: object) -> ProjectIORequest:
        envelope = _require_envelope(value, "project_io_request", "project_io_request")
        _require_exact_keys(envelope, _REQUEST_FIELDS, "project_io_request")
        _require_record_size({"project_io_request": _json_copy(envelope)}, "project_io_request")
        return cls(**dict(envelope))


@dataclass(frozen=True, slots=True)
class ProjectIOProcess:
    request: ProjectIORequest
    pid: int
    start_time_ticks: int
    started_at: str
    state: str

    def __post_init__(self) -> None:
        if not isinstance(self.request, ProjectIORequest):
            raise ValueError("process request identity is invalid.")
        if type(self.pid) is not int or self.pid <= 0:
            raise ValueError("process pid must be a positive integer.")
        if type(self.start_time_ticks) is not int or self.start_time_ticks <= 0:
            raise ValueError("process start_time_ticks must be a positive integer.")
        _require_timestamp(self.started_at, "started_at")
        if self.state not in PROJECT_IO_PROCESS_STATES:
            raise ValueError("process state is invalid.")
        _require_record_size({"project_io_process": self._payload()}, "project_io_process")

    def _payload(self) -> dict[str, Any]:
        return {
            **self.request._payload(),
            "pid": self.pid,
            "start_time_ticks": self.start_time_ticks,
            "started_at": self.started_at,
            "state": self.state,
        }

    def to_dict(self) -> dict[str, Any]:
        value = {"project_io_process": self._payload()}
        _require_record_size(value, "project_io_process")
        return value

    @classmethod
    def from_dict(cls, value: object) -> ProjectIOProcess:
        envelope = _require_envelope(value, "project_io_process", "project_io_process")
        _require_exact_keys(
            envelope,
            frozenset({*_REQUEST_FIELDS, "pid", "start_time_ticks", "started_at", "state"}),
            "project_io_process",
        )
        _require_record_size({"project_io_process": _json_copy(envelope)}, "project_io_process")
        request = ProjectIORequest(**{key: envelope[key] for key in _REQUEST_FIELDS})
        return cls(
            request=request,
            pid=envelope["pid"],
            start_time_ticks=envelope["start_time_ticks"],
            started_at=envelope["started_at"],
            state=envelope["state"],
        )


@dataclass(frozen=True, slots=True)
class ProjectIOResult:
    request: ProjectIORequest
    status: str
    reason_code: str | None
    completed_at: str
    evidence: Mapping[str, Any]
    scan_yield: ScanYield | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, ProjectIORequest):
            raise ValueError("result request identity is invalid.")
        if self.status not in PROJECT_IO_RESULT_STATUSES:
            raise ValueError("result status is invalid.")
        if self.reason_code is not None and self.reason_code not in {
            "project_io_binding_validation_failed",
            "project_io_upgrade_service_failed",
            "project_io_submission_control_service_failed",
            "project_io_observation_service_failed",
            "project_io_progress_projection_failed",
            "project_io_legacy_capture_read_failed",
            "project_io_legacy_capture_scan_failed",
            "project_io_recovery_source_hold_failed",
            "project_io_recovery_admission_failed",
            "project_io_recovery_source_release_failed",
            "project_io_recovery_group_authority_failed",
            "project_io_recovery_capture_transition_failed",
            "project_io_scheduler_observation_failed",
            "project_io_idle_job_probe_failed",
            "project_io_idle_decision_guard_unavailable",
            "project_io_scheduler_claim_failed_before_commit",
            "project_io_scheduler_launch_authorize_failed",
            "project_io_scheduler_reservation_reconcile_failed",
            "project_io_scheduler_due_offer_failed",  # QQTOOLS-COMPAT-0037
            "project_io_scheduler_ready_index_build_failed",
            "project_io_maintenance_descriptor_advance_failed",
            "project_io_maintenance_flush_event_failed",
            "project_io_machine_snapshot_publish_failed",
            "project_io_registration_renew_failed",
            "project_io_activation_observe_failed",
            "project_io_activation_consumer_register_failed",
            "project_io_activation_consumer_ack_failed",
            "project_io_activation_consumer_retire_failed",
            "project_io_scheduling_readiness_publish_failed",
            "project_io_authority_service_failed",
            "project_io_authority_renewal_failed",
            "project_io_authority_orphan_recovery_failed",
            "project_io_authority_termination_commit_failed",
            "project_io_authority_terminal_observe_failed",
            "project_io_authority_terminal_publish_failed",
            "project_io_authority_running_publish_failed",
            "project_io_worker_exited_without_result",
            "project_io_executor_epoch_fenced",
            "project_io_outcome_unknown",
            "project_io_protocol_invalid",
        }:
            raise ValueError("result reason_code is invalid.")
        if (self.status == "completed" and self.reason_code is not None) or (
            self.status == "fenced" and self.reason_code != "project_io_executor_epoch_fenced"
        ):
            raise ValueError("result status and reason_code do not agree.")
        if self.status in {"retryable_error", "outcome_unknown"} and self.reason_code is None:
            raise ValueError("retryable or unknown results require a stable reason_code.")
        _require_timestamp(self.completed_at, "completed_at")
        evidence = _require_mapping(self.evidence, "result evidence")
        if self.scan_yield is not None and (
            not isinstance(self.scan_yield, ScanYield)
            or self.status != "completed"
            or self.request.operation_kind not in SCAN_OPERATIONS
        ):
            raise ValueError("scan yield requires a completed ready scan")
        normalized_evidence = _validate_evidence(self.request, self.status, evidence)
        object.__setattr__(self, "evidence", _freeze_json(normalized_evidence))
        _require_record_size({"project_io_result": self._payload()}, "project_io_result")

    def _payload(self) -> dict[str, Any]:
        return {
            **self.request._payload(),
            "status": self.status,
            "reason_code": self.reason_code,
            "completed_at": self.completed_at,
            "evidence": _json_copy(self.evidence),
            **({"scan_yield": asdict(self.scan_yield)} if self.scan_yield is not None else {}),
        }

    def to_dict(self) -> dict[str, Any]:
        value = {"project_io_result": self._payload()}
        _require_record_size(value, "project_io_result")
        return value

    @classmethod
    def from_dict(cls, value: object) -> ProjectIOResult:
        envelope = _require_envelope(value, "project_io_result", "project_io_result")
        result_keys = frozenset({*_REQUEST_FIELDS, "status", "reason_code", "completed_at", "evidence"})
        sample = None
        if "scan_yield" in envelope:
            result_keys |= {"scan_yield"}
            fields = _require_mapping(envelope["scan_yield"], "scan_yield")
            _require_exact_keys(fields, frozenset(ScanYield.__dataclass_fields__), "scan_yield")
            sample = ScanYield(**fields)
        _require_exact_keys(envelope, result_keys, "project_io_result")
        _require_record_size({"project_io_result": _json_copy(envelope)}, "project_io_result")
        request = ProjectIORequest(**{key: envelope[key] for key in _REQUEST_FIELDS})
        return cls(
            request=request,
            status=envelope["status"],
            reason_code=envelope["reason_code"],
            completed_at=envelope["completed_at"],
            evidence=envelope["evidence"],
            scan_yield=sample,
        )


def _validate_authority_source_revision_pair(value: object, label: str) -> dict[str, JSONScalar]:
    revisions = _require_mapping(value, label)
    _require_exact_keys(revisions, frozenset({"task", "attempt_digest"}), label)
    task_revision = _require_nonnegative_int(revisions["task"], f"{label}.task")
    attempt_digest = revisions["attempt_digest"]
    if not isinstance(attempt_digest, str) or not _SHA256_DIGEST.fullmatch(attempt_digest):
        raise ValueError(f"{label}.attempt_digest is invalid.")
    return {"task": task_revision, "attempt_digest": attempt_digest}


def _validate_activation_epoch(value: object, label: str) -> str:
    text = _require_text(value, label, maximum=32)
    try:
        parsed = uuid.UUID(hex=text)
    except (AttributeError, ValueError) as exc:
        raise ValueError(f"{label} must be a canonical nonzero UUID hex value.") from exc
    if parsed.int == 0 or text != parsed.hex:
        raise ValueError(f"{label} must be a canonical nonzero UUID hex value.")
    return text


def _validate_activation_checkpoint(value: object, label: str) -> dict[str, Any]:
    checkpoint = dict(_require_mapping(value, label))
    _require_exact_keys(checkpoint, frozenset({"epoch", "sequence"}), label)
    checkpoint["epoch"] = _validate_activation_epoch(checkpoint["epoch"], f"{label}.epoch")
    checkpoint["sequence"] = _require_nonnegative_int(checkpoint["sequence"], f"{label}.sequence", positive=True)
    return checkpoint


@dataclass(frozen=True, slots=True)
class ProjectIOEpoch:
    protocol_version: int
    runtime_id: str
    executor_epoch: str
    active: bool
    created_at: str
    completion_sequence: int

    def __post_init__(self) -> None:
        payload = self._payload()
        _require_exact_keys(
            payload,
            frozenset(
                {"protocol_version", "runtime_id", "executor_epoch", "active", "created_at", "completion_sequence"}
            ),
            "project_io_epoch",
        )
        if type(self.protocol_version) is not int or self.protocol_version != PROJECT_IO_PROTOCOL_VERSION:
            raise ValueError("Project I/O epoch protocol version is unsupported.")
        runtime_id = _require_text(self.runtime_id, "runtime_id", maximum=64)
        if not _RUNTIME_ID.fullmatch(runtime_id):
            raise ValueError("runtime_id must be a lowercase 64-character hexadecimal ID.")
        epoch = _require_text(self.executor_epoch, "executor_epoch", maximum=32)
        if not _HEX_ID.fullmatch(epoch):
            raise ValueError("executor_epoch must be a lowercase 32-character hexadecimal ID.")
        if type(self.active) is not bool:
            raise ValueError("epoch active must be a boolean.")
        _require_timestamp(self.created_at, "created_at")
        if type(self.completion_sequence) is not int or self.completion_sequence < 0:
            raise ValueError("completion_sequence must be a nonnegative integer.")
        _require_record_size({"project_io_epoch": payload}, "project_io_epoch")

    def _payload(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "runtime_id": self.runtime_id,
            "executor_epoch": self.executor_epoch,
            "active": self.active,
            "created_at": self.created_at,
            "completion_sequence": self.completion_sequence,
        }

    def to_dict(self) -> dict[str, Any]:
        value = {"project_io_epoch": self._payload()}
        _require_record_size(value, "project_io_epoch")
        return value

    @classmethod
    def from_dict(cls, value: object) -> ProjectIOEpoch:
        envelope = _require_envelope(value, "project_io_epoch", "project_io_epoch")
        keys = frozenset(
            {"protocol_version", "runtime_id", "executor_epoch", "active", "created_at", "completion_sequence"}
        )
        _require_exact_keys(envelope, keys, "project_io_epoch")
        _require_record_size({"project_io_epoch": dict(envelope)}, "project_io_epoch")
        return cls(**dict(envelope))


from .evidence_validation import _validate_activation_consumer_rejection as _validate_activation_consumer_rejection
from .evidence_validation import _validate_evidence as _validate_evidence
from .evidence_validation import _validate_observed_authority_revisions as _validate_observed_authority_revisions
from .evidence_validation import _validate_terminal_lifecycle_event as _validate_terminal_lifecycle_event
from .request_params import _bounded_json_value as _bounded_json_value
from .request_params import _request_parameters as _request_parameters
from .request_params import _validate_machine_reservation as _validate_machine_reservation
from .request_params import _validate_offer as _validate_offer
