"""Evidence validation for Project I/O result records."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any, Mapping

from ....runtime.project_activation_consumers import ACTIVATION_CONSUMER_GENERATION_RETIRED
from ....runtime.submission_control_continuation import submission_control_continuation
from ...group_service_transport import validate_group_service_advance_evidence, validate_group_service_probe_evidence
from ...progress_transport import progress_evidence
from ...recovery_transport import (
    legacy_capture_evidence,
    legacy_scan_evidence,
    recovery_admission_evidence,
    recovery_completion_evidence,
    source_hold_evidence,
)
from . import quiescence, scheduler
from .fields import _require_exact_keys, _require_identifier, _require_nonnegative_int, _require_text
from .records import (
    _AUTHORITY_ORPHAN_RECOVERY_OUTCOMES,
    _AUTHORITY_RENEWAL_OUTCOMES,
    _AUTHORITY_SERVICE_OUTCOMES,
    _AUTHORITY_SERVICE_REASONS,
    _CLAIM_REASONS,
    _EXCEPTION_TYPE,
    _HEX_ID,
    _LAUNCH_AUTHORIZATION_DENIAL_REASONS,
    _OBSERVATION_REASONS,
    _PROJECT_IO_STALE_REASONS,
    _PROJECT_IO_TERMINAL_PHASES,
    _SHA256_DIGEST,
    RESERVATION_RECONCILE_RELEASE_REASONS,
    JSONScalar,
    _json_copy,
    _require_mapping,
    _require_timestamp,
    _validate_activation_checkpoint,
    _validate_activation_epoch,
    _validate_candidate,
    _validate_claim_identity,
    _validate_reservation_identity,
    _validate_supervised_process_identity,
)

if TYPE_CHECKING:
    from .records import ProjectIORequest


def _validate_observed_authority_revisions(value: object, label: str) -> dict[str, JSONScalar]:
    revisions = _require_mapping(value, label)
    _require_exact_keys(revisions, frozenset({"task", "attempt_digest"}), label)
    task_revision = revisions["task"]
    if task_revision is not None:
        task_revision = _require_nonnegative_int(task_revision, f"{label}.task")
    attempt_digest = revisions["attempt_digest"]
    if attempt_digest is not None and (
        not isinstance(attempt_digest, str) or not _SHA256_DIGEST.fullmatch(attempt_digest)
    ):
        raise ValueError(f"{label}.attempt_digest is invalid.")
    return {"task": task_revision, "attempt_digest": attempt_digest}


def _validate_terminal_lifecycle_event(value: object, label: str) -> dict[str, Any]:
    event = dict(_require_mapping(value, label))
    expected = frozenset(
        {
            "event_type",
            "task_id",
            "attempt_id",
            "attempt_number",
            "previous_task_phase",
            "phase",
            "reason",
            "exit_code",
            "execution_machine_name",
            "dispatching_machine_name",
            "finished_at",
            "task_revision",
            "execution_started_at",
            "duration_ms",
            "project_id",
            "project",
            "task_name",
        }
    )
    _require_exact_keys(event, expected, label)
    if event["event_type"] != "task_terminal":
        raise ValueError(f"{label}.event_type is invalid.")
    event["task_id"] = _require_identifier(event["task_id"], f"{label}.task_id")
    event["attempt_id"] = _require_identifier(event["attempt_id"], f"{label}.attempt_id")
    event["attempt_number"] = _require_nonnegative_int(
        event["attempt_number"], f"{label}.attempt_number", positive=True
    )
    if event["previous_task_phase"] not in {"running", "blocked"}:
        raise ValueError(f"{label}.previous_task_phase is invalid.")
    if event["phase"] not in _PROJECT_IO_TERMINAL_PHASES:
        raise ValueError(f"{label}.phase is invalid.")
    event["reason"] = _require_text(event["reason"], f"{label}.reason", maximum=256)
    if event["exit_code"] is not None and type(event["exit_code"]) is not int:
        raise ValueError(f"{label}.exit_code is invalid.")
    for field in ("execution_machine_name", "dispatching_machine_name"):
        event[field] = _require_identifier(event[field], f"{label}.{field}")
    event["finished_at"] = _require_timestamp(event["finished_at"], f"{label}.finished_at")
    event["task_revision"] = _require_nonnegative_int(event["task_revision"], f"{label}.task_revision", positive=True)
    started_at = event["execution_started_at"]
    if started_at is not None:
        event["execution_started_at"] = _require_timestamp(started_at, f"{label}.execution_started_at")
    duration_ms = event["duration_ms"]
    if duration_ms is not None:
        event["duration_ms"] = _require_nonnegative_int(duration_ms, f"{label}.duration_ms")
    project_id = event["project_id"]
    if project_id is not None:
        event["project_id"] = _require_identifier(project_id, f"{label}.project_id")
    event["project"] = _require_text(event["project"], f"{label}.project", maximum=4096)
    task_name = event["task_name"]
    if task_name is not None:
        if not isinstance(task_name, str) or len(json.dumps(task_name, ensure_ascii=False).encode("utf-8")) > 16_384:
            raise ValueError(f"{label}.task_name is invalid.")
    return event


def _validate_evidence(request: ProjectIORequest, status: str, value: Mapping[str, Any]) -> dict[str, Any]:
    evidence = dict(value)
    if status == "completed":
        idle_key = set()
        if request.operation_kind in {"registration_renew", "validate_binding"} and "upgrade_idle" in evidence:
            if type(evidence["upgrade_idle"]) is not bool:
                raise ValueError("upgrade_idle must be boolean")
            idle_key.add("upgrade_idle")
        if request.operation_kind == "validate_binding":
            expected = {"project_id", "shared_root", "schema_version", "required_capabilities"}
            _require_exact_keys(evidence, frozenset(expected | idle_key), "validate_binding evidence")
            if evidence["project_id"] != request.project_id or evidence["shared_root"] != request.canonical_shared_root:
                raise ValueError("completed binding evidence does not match the request identity.")
            if type(evidence["schema_version"]) is not int or evidence["schema_version"] <= 0:
                raise ValueError("schema_version evidence must be a positive integer.")
            capabilities = evidence["required_capabilities"]
            if (
                not isinstance(capabilities, list | tuple)
                or len(capabilities) > 32
                or any(not isinstance(item, str) or not item or len(item) > 128 for item in capabilities)
                or len(set(capabilities)) != len(capabilities)
            ):
                raise ValueError("required_capabilities evidence is invalid.")
            evidence["required_capabilities"] = list(capabilities)
        elif request.operation_kind == "scheduler_due_offer":
            scheduler.validate_due_offer_evidence(evidence)
        elif request.operation_kind == "scheduler_ready_index_build":
            scheduler.validate_ready_index_build_evidence(evidence)
        elif request.operation_kind == "maintenance_descriptor_advance":
            _require_exact_keys(
                evidence,
                frozenset({"maintenance_state", "next_due_at", "more", "idle_blocking"}),
                "maintenance_descriptor_advance evidence",
            )
            if evidence["maintenance_state"] not in {
                "idle",
                "waiting",
                "pending",
                "running",
                "completed",
                "intervention",
            }:
                raise ValueError("maintenance_descriptor_advance maintenance_state is invalid.")
            if type(evidence["more"]) is not bool:
                raise ValueError("maintenance_descriptor_advance more must be a boolean.")
            if type(evidence["idle_blocking"]) is not bool:
                raise ValueError("maintenance_descriptor_advance idle_blocking must be a boolean.")
            if evidence["idle_blocking"] and evidence["maintenance_state"] != "waiting":
                raise ValueError("maintenance_descriptor_advance idle_blocking requires waiting state.")
            next_due_at = evidence["next_due_at"]
            if evidence["maintenance_state"] == "waiting":
                if next_due_at is not None:
                    evidence["next_due_at"] = _require_timestamp(
                        next_due_at,
                        "maintenance_descriptor_advance next_due_at",
                    )
            elif next_due_at is not None:
                raise ValueError("maintenance_descriptor_advance next_due_at must be null outside waiting state.")
        elif request.operation_kind == "idle_decision_guard":
            _require_exact_keys(evidence, frozenset({"closed"}), "idle_decision_guard evidence")
            if evidence["closed"] is not True:
                raise ValueError("idle_decision_guard durable evidence only describes session closure.")
        elif request.operation_kind in quiescence.OPERATIONS:
            quiescence.validate_evidence(evidence)
        elif request.operation_kind == "scheduler_primary_probe":
            if evidence.get("scheduling_model") != "ranked_queue_v1":
                raise ValueError("scheduler_primary_probe evidence must declare scheduling_model='ranked_queue_v1'.")
            allowed_ranked = frozenset(
                {"scheduling_model", "demand", "probe_state", "route_revisions", "emptiness_witness"}
            )
            required_ranked = frozenset({"scheduling_model", "demand", "probe_state", "route_revisions"})
            actual_keys = frozenset(evidence)
            if not required_ranked.issubset(actual_keys) or not actual_keys.issubset(allowed_ranked):
                raise ValueError("ranked scheduler_primary_probe evidence keys are invalid.")
            if evidence["demand"] not in {
                "runnable_now",
                "waiting_for_aggregation",
                "no_primary_demand",
                "unresolved",
            }:
                raise ValueError("primary probe demand is invalid.")
            # QQTOOLS-COMPAT-0037: L1 v1.4.6 wire-envelope shim emits route_revisions=None.
            if evidence["route_revisions"] is not None:
                raise ValueError("ranked primary probe route_revisions must be null.")
            if evidence["probe_state"] is not None:
                ps = _require_mapping(evidence["probe_state"], "primary probe_state")
                if ps.get("scheduling_model") != "ranked_queue_v1":
                    raise ValueError(
                        "ranked primary probe probe_state must declare scheduling_model='ranked_queue_v1'."
                    )
                evidence["probe_state"] = _json_copy(ps)
            if evidence["demand"] == "no_primary_demand" and (
                "emptiness_witness" not in evidence or evidence["emptiness_witness"] is None
            ):
                raise ValueError("ranked no_primary_demand primary probe requires an emptiness_witness.")
            if "emptiness_witness" in evidence:
                if evidence["demand"] != "no_primary_demand":
                    raise ValueError("non-absence primary probe cannot supply an emptiness_witness.")
                witness = dict(_require_mapping(evidence["emptiness_witness"], "ranked emptiness_witness"))
                _require_exact_keys(
                    witness,
                    frozenset(
                        {
                            "scheduling_model",
                            "index_revision",
                            "rebuild_generation",
                            "owners_revision",
                            "owners_digest",
                            "groups_digest",
                            "activation_epoch",
                            "activation_sequence",
                            "min_aggregation_needed",
                            "min_exceeded_visible_needed",
                            "limit_blocked_group_usage",
                            "earliest_offer_deadline_utc",
                        }
                    ),
                    "ranked emptiness_witness",
                )
                if witness["scheduling_model"] != "ranked_queue_v1":
                    raise ValueError("ranked emptiness_witness scheduling_model is invalid.")
                for int_field in ("index_revision", "rebuild_generation", "owners_revision"):
                    _require_nonnegative_int(witness[int_field], f"emptiness_witness {int_field}")
                for digest_field in ("owners_digest", "groups_digest"):
                    if not isinstance(witness[digest_field], str):
                        raise ValueError(f"emptiness_witness {digest_field} is invalid.")
                if witness["activation_epoch"] is not None:
                    witness["activation_epoch"] = _validate_activation_epoch(
                        witness["activation_epoch"], "emptiness_witness activation_epoch"
                    )
                if witness["activation_sequence"] is not None:
                    _require_nonnegative_int(witness["activation_sequence"], "emptiness_witness activation_sequence")
                if (witness["activation_epoch"] is None) != (witness["activation_sequence"] is None):
                    raise ValueError("emptiness_witness activation epoch and sequence must pair.")
                for cap_field in ("min_aggregation_needed", "min_exceeded_visible_needed"):
                    if witness[cap_field] is not None:
                        _require_nonnegative_int(witness[cap_field], f"emptiness_witness {cap_field}")
                w_usage = dict(_require_mapping(witness["limit_blocked_group_usage"], "limit_blocked_group_usage"))
                for g_name, g_used in w_usage.items():
                    _require_identifier(g_name, "limit_blocked_group_usage group_name")
                    _require_nonnegative_int(g_used, "limit_blocked_group_usage value")
                witness["limit_blocked_group_usage"] = w_usage
                # QQTOOLS-COMPAT-0037: L1 v1.4.6 wire-envelope shim emits earliest_offer_deadline_utc=None.
                if witness["earliest_offer_deadline_utc"] is not None:
                    raise ValueError("ranked emptiness_witness earliest_offer_deadline_utc must be null.")
                evidence["emptiness_witness"] = witness
        elif request.operation_kind == "scheduler_verify_primary_emptiness":
            _require_exact_keys(
                evidence,
                frozenset({"verified_project_ids", "stale_project_ids"}),
                "scheduler_verify_primary_emptiness evidence",
            )
            seen_ids: set[str] = set()
            for field_name in ("verified_project_ids", "stale_project_ids"):
                values = evidence[field_name]
                if not isinstance(values, list | tuple):
                    raise ValueError(f"scheduler_verify_primary_emptiness {field_name} must be a list.")
                validated_ids: list[str] = []
                for item in values:
                    validated = _require_identifier(item, field_name)
                    if validated in seen_ids:
                        raise ValueError("scheduler_verify_primary_emptiness project_ids must be unique.")
                    seen_ids.add(validated)
                    validated_ids.append(validated)
                evidence[field_name] = validated_ids
        elif request.operation_kind == "scheduler_observe":
            if evidence.get("scheduling_model") != "ranked_queue_v1":
                raise ValueError("scheduler_observe evidence must declare scheduling_model='ranked_queue_v1'.")
            _require_exact_keys(
                evidence,
                frozenset(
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
                ),
                "ranked scheduler_observe evidence",
            )
            if evidence["outcome"] not in {"candidate", "none"}:
                raise ValueError("scheduler_observe outcome is invalid.")
            if evidence["reason"] not in _OBSERVATION_REASONS:
                raise ValueError("scheduler_observe reason is invalid.")
            if evidence["cursor"] is not None:
                raise ValueError("ranked scheduler_observe cursor must be null.")
            revisions = dict(_require_mapping(evidence["source_revisions"], "scheduler_observe source_revisions"))
            if not set(revisions).issubset({"ready_v3_index"}):
                raise ValueError("scheduler_observe source_revisions has unknown fields.")
            if "ready_v3_index" in revisions:
                revisions["ready_v3_index"] = _require_nonnegative_int(
                    revisions["ready_v3_index"], "source_revisions.ready_v3_index"
                )
            evidence["source_revisions"] = revisions
            candidate = evidence["candidate"]
            if evidence["outcome"] == "candidate":
                candidate = _validate_candidate(candidate)
                if candidate["lane"] != request.parameters["lane"]:
                    raise ValueError("observed candidate lane differs from the request.")
                if candidate["admission_role"] != request.parameters["admission_role"]:
                    raise ValueError("observed candidate role differs from the request.")
                if evidence["reason"] != "candidate_ready":
                    raise ValueError("candidate observation must use candidate_ready reason.")
                evidence["candidate"] = candidate
            elif candidate is not None:
                raise ValueError("no-candidate observation must not contain a candidate.")
            elif evidence["reason"] == "candidate_ready":
                raise ValueError("empty observation cannot use candidate_ready reason.")
        elif request.operation_kind == "scheduler_claim":
            outcome = evidence.get("outcome")
            if outcome == "claimed":
                fields = {
                    "outcome",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "reservation_id",
                    "gpu_ids",
                    "cpu_slots",
                    "cursor_routes",
                }
                _require_exact_keys(evidence, frozenset(fields), "scheduler_claim evidence")
                if evidence["cursor_routes"] is not None:
                    raise ValueError("claimed scheduler_claim evidence cannot advance cursors.")
                for field in ("attempt_id", "reservation_id"):
                    evidence[field] = _require_identifier(evidence[field], f"scheduler_claim.{field}")
                candidate = request.parameters["candidate"]
                offer = request.parameters["offer"]
                if (
                    evidence["attempt_id"] != candidate["attempt_id"]
                    or evidence["attempt_number"] != candidate["attempt_number"]
                    or evidence["fencing_token"] != candidate["fencing_token"]
                    or evidence["reservation_id"] != offer["reservation_id"]
                ):
                    raise ValueError("scheduler_claim evidence does not match its request.")
                gpu_ids = evidence["gpu_ids"]
                if (
                    not isinstance(gpu_ids, list | tuple)
                    or any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in gpu_ids)
                    or len(set(gpu_ids)) != len(gpu_ids)
                    or tuple(gpu_ids) != tuple(offer["gpu_ids"])
                    or evidence["cpu_slots"] != offer["cpu_slots"]
                ):
                    raise ValueError("scheduler_claim resources differ from its offer.")
                evidence["gpu_ids"] = list(gpu_ids)
            elif outcome == "no_claim":
                _require_exact_keys(
                    evidence,
                    frozenset({"outcome", "reason", "cursor_routes"}),
                    "scheduler_claim evidence",
                )
                if evidence["reason"] not in _CLAIM_REASONS:
                    raise ValueError("scheduler_claim reason is invalid.")
                if evidence["cursor_routes"] is not None:
                    raise ValueError("ranked scheduler_claim cursor_routes must be null.")
            else:
                raise ValueError("scheduler_claim outcome is invalid.")
        elif request.operation_kind == "scheduler_launch_authorize":
            outcome = evidence.get("outcome")
            expected_identity = dict(request.parameters["claim_identity"])
            if outcome == "authorized":
                _require_exact_keys(
                    evidence,
                    frozenset({"outcome", "claim_identity", "launch_id", "launch_handoff_timeout_seconds"}),
                    "scheduler_launch_authorize evidence",
                )
                identity = _validate_claim_identity(evidence["claim_identity"])
                if identity != expected_identity:
                    raise ValueError("launch authorization identity differs from its request.")
                launch_id = _require_text(evidence["launch_id"], "launch_id", maximum=32)
                if not _HEX_ID.fullmatch(launch_id):
                    raise ValueError("launch_id must be a lowercase 32-character hexadecimal ID.")
                timeout = evidence["launch_handoff_timeout_seconds"]
                if (
                    type(timeout) not in {int, float}
                    or (type(timeout) is float and not math.isfinite(timeout))
                    or timeout < 1
                    or timeout > 300
                ):
                    raise ValueError("launch_handoff_timeout_seconds is invalid.")
                evidence["claim_identity"] = identity
            elif outcome == "denied":
                _require_exact_keys(
                    evidence,
                    frozenset({"outcome", "claim_identity", "reason"}),
                    "scheduler_launch_authorize evidence",
                )
                identity = _validate_claim_identity(evidence["claim_identity"])
                if identity != expected_identity:
                    raise ValueError("launch authorization identity differs from its request.")
                if evidence["reason"] not in _LAUNCH_AUTHORIZATION_DENIAL_REASONS:
                    raise ValueError("scheduler_launch_authorize reason is invalid.")
                evidence["claim_identity"] = identity
            else:
                raise ValueError("scheduler_launch_authorize outcome is invalid.")
        elif request.operation_kind == "scheduler_reservation_reconcile":
            _require_exact_keys(
                evidence,
                frozenset(
                    {
                        "outcome",
                        "reservation_identity",
                        "reason",
                        "target_attempt_id",
                        "target_fencing_token",
                    }
                ),
                "scheduler_reservation_reconcile evidence",
            )
            identity = _validate_reservation_identity(evidence["reservation_identity"])
            expected_identity = _validate_reservation_identity(request.parameters["reservation_identity"])
            if identity != expected_identity:
                raise ValueError("reservation reconciliation identity differs from its request.")
            outcome = evidence["outcome"]
            reason = evidence["reason"]
            target_attempt_id = evidence["target_attempt_id"]
            target_fencing_token = evidence["target_fencing_token"]
            if outcome in {"retained", "prelaunch_retained", "recovered", "isolated"}:
                if reason is not None or target_attempt_id is not None or target_fencing_token is not None:
                    raise ValueError("reservation reconciliation outcome contains invalid authority.")
            elif outcome == "release":
                if (
                    reason not in RESERVATION_RECONCILE_RELEASE_REASONS
                    or target_attempt_id is not None
                    or target_fencing_token is not None
                ):
                    raise ValueError("reservation release evidence is invalid.")
            elif outcome == "retag":
                target_attempt_id = _require_identifier(
                    target_attempt_id, "scheduler_reservation_reconcile target_attempt_id"
                )
                target_fencing_token = _require_nonnegative_int(
                    target_fencing_token,
                    "scheduler_reservation_reconcile target_fencing_token",
                    positive=True,
                )
                if (
                    reason is not None
                    or target_attempt_id != identity["attempt_id"]
                    or target_fencing_token <= identity["fencing_token"]
                ):
                    raise ValueError("reservation retag evidence is invalid.")
            else:
                raise ValueError("scheduler_reservation_reconcile outcome is invalid.")
            evidence["reservation_identity"] = identity
        elif request.operation_kind == "maintenance_flush_event":
            _require_exact_keys(
                evidence,
                frozenset({"outcome", "event_id", "sha256", "reason"}),
                "maintenance_flush_event evidence",
            )
            if evidence["outcome"] not in {"flushed", "stale", "missing"}:
                raise ValueError("maintenance_flush_event outcome is invalid.")
            if evidence["event_id"] != request.parameters["event_id"]:
                raise ValueError("maintenance_flush_event event_id differs from its request.")
            if evidence["sha256"] != request.parameters["sha256"]:
                raise ValueError("maintenance_flush_event digest differs from its request.")
            reason = evidence["reason"]
            valid_reasons = {
                "source_missing",
                "source_untrusted",
                "digest_mismatch",
                "invalid_event",
                "identity_mismatch",
                "binding_fence",
            }
            if (
                (evidence["outcome"] == "flushed" and reason is not None)
                or (evidence["outcome"] == "missing" and reason != "source_missing")
                or (evidence["outcome"] == "stale" and reason not in valid_reasons - {"source_missing"})
            ):
                raise ValueError("maintenance_flush_event reason does not match its outcome.")
        elif request.operation_kind == "machine_snapshot_publish":
            _require_exact_keys(
                evidence,
                frozenset({"outcome", "snapshot_at", "reason"}),
                "machine_snapshot_publish evidence",
            )
            if evidence["outcome"] not in {"published", "stale"}:
                raise ValueError("machine_snapshot_publish outcome is invalid.")
            if evidence["snapshot_at"] != request.parameters["snapshot_at"]:
                raise ValueError("machine_snapshot_publish timestamp differs from its request.")
            reason = evidence["reason"]
            if (evidence["outcome"] == "published" and reason is not None) or (
                evidence["outcome"] == "stale" and reason != "binding_fence"
            ):
                raise ValueError("machine_snapshot_publish reason does not match its outcome.")
        elif request.operation_kind == "registration_renew":
            _require_exact_keys(
                evidence,
                frozenset({"outcome", "renewed", "eligibility_expires_at", "renew_after_seconds", "reason"} | idle_key),
                "registration_renew evidence",
            )
            if evidence["outcome"] not in {"eligible", "stale"} or type(evidence["renewed"]) is not bool:
                raise ValueError("registration_renew outcome or renewed flag is invalid.")
            if evidence["outcome"] == "eligible":
                if evidence["reason"] is not None:
                    raise ValueError("eligible registration_renew evidence cannot have a reason.")
                evidence["eligibility_expires_at"] = _require_timestamp(
                    evidence["eligibility_expires_at"], "eligibility_expires_at"
                )
                renew_after = evidence["renew_after_seconds"]
                if (
                    type(renew_after) not in {int, float}
                    or not math.isfinite(renew_after)
                    or renew_after < 0
                    or renew_after > 86_400
                ):
                    raise ValueError("registration_renew renew_after_seconds is invalid.")
            else:
                if evidence["renewed"] is not False:
                    raise ValueError("stale registration_renew evidence cannot be renewed.")
                if (
                    evidence["eligibility_expires_at"] is not None
                    or evidence["renew_after_seconds"] is not None
                    or evidence["reason"] != "binding_fence"
                ):
                    raise ValueError("stale registration_renew evidence is invalid.")
        elif request.operation_kind == "recovery_admission":
            evidence = recovery_admission_evidence(evidence)
        elif request.operation_kind == "recovery_source_release":
            evidence = recovery_completion_evidence(evidence, completed_state="released")
        elif request.operation_kind == "recovery_group_authority":
            evidence = recovery_completion_evidence(evidence, completed_state="active")
        elif request.operation_kind == "recovery_capture_transition":
            evidence = recovery_completion_evidence(
                evidence, completed_state="retained" if request.parameters["phase"] == "retain" else "normalized"
            )
        elif request.operation_kind == "recovery_source_hold":
            evidence = source_hold_evidence(evidence, request.parameters["capture_id"])
        elif request.operation_kind == "legacy_capture_read":
            evidence = legacy_capture_evidence(evidence, request.parameters)
        elif request.operation_kind == "legacy_capture_scan":
            evidence = legacy_scan_evidence(evidence, request.parameters)
        elif request.operation_kind == "progress_projection":
            evidence = progress_evidence(
                _json_copy(evidence), _json_copy(request.parameters), request.registration_generation
            )
        elif request.operation_kind == "group_service_probe":
            evidence = validate_group_service_probe_evidence(evidence)
        elif request.operation_kind == "group_service_advance":
            evidence = validate_group_service_advance_evidence(evidence, request.parameters["candidate"])
        elif request.operation_kind == "observation_service":
            _require_exact_keys(
                evidence, frozenset({"state", "quiescent", "reason_code"}), "observation_service evidence"
            )
            if evidence["state"] not in {"active", "building", "waiting", "degraded", "closed"}:
                raise ValueError("Observation service state is invalid.")
            if type(evidence["quiescent"]) is not bool:
                raise ValueError("Observation service quiescence must be boolean.")
            if evidence["reason_code"] not in {"progress", "idle", "blocked", "closed"}:
                raise ValueError("Observation service reason is invalid.")
            if evidence["quiescent"] != (evidence["reason_code"] == "idle"):
                raise ValueError("Observation service quiescence lacks idle evidence.")
            if evidence["quiescent"] and evidence["state"] != "active":
                raise ValueError("Observation idle evidence must be active.")
            if (evidence["state"] == "closed") != (evidence["reason_code"] == "closed"):
                raise ValueError("Observation service closed state is inconsistent.")
        elif request.operation_kind == "submission_control_service":
            _require_exact_keys(
                evidence,
                frozenset({"state", "quiescent", "reason_code", "continuation"}),
                "submission_control_service evidence",
            )
            if evidence["state"] not in {"active", "building", "waiting", "closed"}:
                raise ValueError("Submission-control service state is invalid.")
            if type(evidence["quiescent"]) is not bool:
                raise ValueError("Submission-control service quiescence must be boolean.")
            if evidence["reason_code"] not in {"progress", "idle", "blocked", "closed"}:
                raise ValueError("Submission-control service reason is invalid.")
            if evidence["quiescent"] != (evidence["reason_code"] == "idle"):
                raise ValueError("Submission-control service quiescence lacks idle evidence.")
            if not isinstance(evidence["continuation"], Mapping):
                raise ValueError("Submission-control continuation must be an object.")
            cursor = submission_control_continuation(evidence["continuation"])
            if evidence["quiescent"] and (cursor["pending_offset"] or cursor["pending_had_work"]):
                raise ValueError("Submission-control idle evidence has an incomplete sweep.")
        elif request.operation_kind == "upgrade_service":
            _require_exact_keys(
                evidence,
                frozenset({"state", "pending", "can_run", "admission_blocked", "idle_blocking", "next_probe_at"})
                | (evidence.keys() & {"census_blocking", "migration"}),
                "upgrade_service evidence",
            )
            if evidence["state"] not in {
                "idle",
                "runnable",
                "waiting",
                "paused",
                "pause_pending",
                "repair_required",
                "ready_to_resume",
                "completed",
                "inaccessible",
            }:
                raise ValueError("upgrade_service state is invalid.")
            if "census_blocking" in evidence and type(evidence["census_blocking"]) is not bool:
                raise ValueError("Invalid census_blocking flag.")
            if "migration" in evidence:
                summary = evidence["migration"]
                if not isinstance(summary, Mapping) or set(summary) - {"machines"} != {
                    "name",
                    "phase",
                    "state",
                    "blocker",
                }:
                    raise ValueError("Invalid upgrade blocker summary.")
                for key in ("name", "phase", "state", "blocker"):
                    _require_identifier(summary[key], key)
                names = summary.get("machines", [])
                if not isinstance(names, list | tuple) or len(names) > 3:
                    raise ValueError("Invalid blocking machine sample.")
                for machine in names:
                    _require_identifier(machine, "machine")
            for name in ("pending", "can_run", "admission_blocked", "idle_blocking"):
                if type(evidence[name]) is not bool:
                    raise ValueError(f"upgrade_service {name} must be a boolean.")
            if evidence["next_probe_at"] is not None:
                _require_timestamp(evidence["next_probe_at"], "upgrade_service next_probe_at")
        elif request.operation_kind == "activation_observe":
            _require_exact_keys(
                evidence,
                frozenset({"outcome", "checkpoint", "replay"}),
                "activation_observe evidence",
            )
            if evidence["outcome"] != "observed":
                raise ValueError("activation_observe outcome is invalid.")
            checkpoint = evidence["checkpoint"]
            if checkpoint is not None:
                checkpoint = _validate_activation_checkpoint(checkpoint, "activation_observe.checkpoint")
            replay = evidence["replay"]
            if checkpoint is None:
                if replay is not None:
                    raise ValueError("activation_observe replay requires a checkpoint.")
            else:
                replay = dict(_require_mapping(replay, "activation_observe.replay"))
                _require_exact_keys(
                    replay,
                    frozenset({"epoch", "sequence", "reconstructed_floor", "complete"}),
                    "activation_observe.replay",
                )
                replay["epoch"] = _validate_activation_epoch(replay["epoch"], "activation_observe.replay.epoch")
                replay["sequence"] = _require_nonnegative_int(
                    replay["sequence"],
                    "activation_observe.replay.sequence",
                    positive=True,
                )
                floor = replay["reconstructed_floor"]
                if floor is not None:
                    floor = _require_nonnegative_int(
                        floor,
                        "activation_observe.replay.reconstructed_floor",
                        positive=True,
                    )
                if (
                    replay["epoch"] != checkpoint["epoch"]
                    or replay["sequence"] > checkpoint["sequence"]
                    or (floor is not None and floor > replay["sequence"])
                    or type(replay["complete"]) is not bool
                    or replay["complete"] != (replay["sequence"] == checkpoint["sequence"])
                ):
                    raise ValueError("activation_observe replay evidence is inconsistent.")
                if (
                    request.parameters["replay_epoch"] == checkpoint["epoch"]
                    and replay["sequence"] < request.parameters["replay_sequence"]
                ):
                    raise ValueError("activation_observe replay moved backwards.")
                replay["reconstructed_floor"] = floor
            evidence["checkpoint"] = checkpoint
            evidence["replay"] = replay
        elif request.operation_kind == "activation_consumer_register":
            outcome = evidence.get("outcome")
            if outcome == "registered":
                _require_exact_keys(
                    evidence,
                    frozenset({"outcome", "acknowledgement"}),
                    "activation_consumer_register evidence",
                )
                if evidence["acknowledgement"] is not None:
                    evidence["acknowledgement"] = _validate_activation_checkpoint(
                        evidence["acknowledgement"], "activation_consumer_register.acknowledgement"
                    )
            elif outcome in {"stale", "retired"}:
                _validate_activation_consumer_rejection(evidence)
            else:
                raise ValueError("activation_consumer_register outcome is invalid.")
        elif request.operation_kind == "activation_consumer_ack":
            outcome = evidence.get("outcome")
            if outcome == "acknowledged":
                _require_exact_keys(
                    evidence,
                    frozenset({"outcome", "acknowledgement"}),
                    "activation_consumer_ack evidence",
                )
                acknowledgement = _validate_activation_checkpoint(
                    evidence["acknowledgement"], "activation_consumer_ack.acknowledgement"
                )
                if acknowledgement != {
                    "epoch": request.parameters["epoch"],
                    "sequence": request.parameters["sequence"],
                }:
                    raise ValueError("activation_consumer_ack evidence differs from its request.")
                evidence["acknowledgement"] = acknowledgement
            elif outcome in {"stale", "retired"}:
                _validate_activation_consumer_rejection(evidence)
            else:
                raise ValueError("activation_consumer_ack outcome is invalid.")
        elif request.operation_kind == "activation_consumer_retire":
            _require_exact_keys(
                evidence,
                frozenset({"outcome", "consumer_existed"}),
                "activation_consumer_retire evidence",
            )
            if evidence["outcome"] not in {"retired", "stale"}:
                raise ValueError("activation_consumer_retire outcome is invalid.")
            if type(evidence["consumer_existed"]) is not bool:
                raise ValueError("activation_consumer_retire consumer_existed must be a boolean.")
            if evidence["outcome"] == "stale" and evidence["consumer_existed"]:
                raise ValueError("stale activation_consumer_retire cannot report an existing consumer.")
        elif request.operation_kind == "scheduling_readiness_publish":
            _require_exact_keys(
                evidence, frozenset({"retired_at", "probe_state"}), "scheduling_readiness_publish evidence"
            )
            if evidence["probe_state"] is not None:
                raw_ps = evidence["probe_state"]
                if not isinstance(raw_ps, Mapping) or raw_ps.get("scheduling_model") != "ranked_queue_v1":
                    raise ValueError("scheduling_readiness_publish probe_state must use ranked_queue_v1.")
                _require_exact_keys(
                    raw_ps,
                    frozenset({"scheduling_model", "continuation"}),
                    "ranked scheduling_readiness_publish probe_state",
                )
                evidence["probe_state"] = _json_copy(raw_ps)
            if evidence["retired_at"] is not None:
                evidence["retired_at"] = _require_timestamp(evidence["retired_at"], "retired_at")
        elif request.operation_kind == "authority_service":
            _require_exact_keys(
                evidence,
                frozenset(
                    {
                        "outcome",
                        "reason",
                        "runtime_id",
                        "executor_epoch",
                        "project_id",
                        "canonical_shared_root",
                        "registration_generation",
                        "registry_revision",
                        "machine_name",
                        "service_action",
                        "task_id",
                        "attempt_id",
                        "attempt_number",
                        "fencing_token",
                        "reservation_id",
                        "process_identity",
                        "source_revisions",
                        "attempt_phase",
                        "authority_granted",
                        "local_effects",
                    }
                ),
                "authority_service evidence",
            )
            parameters = request.parameters
            provenance = {
                "runtime_id": request.runtime_id,
                "executor_epoch": request.executor_epoch,
                "project_id": request.project_id,
                "canonical_shared_root": request.canonical_shared_root,
                "registration_generation": request.registration_generation,
                "registry_revision": request.registry_revision,
            }
            for field, expected in provenance.items():
                if evidence[field] != expected:
                    raise ValueError(f"authority_service evidence {field} differs from its request.")
            for field in (
                "machine_name",
                "service_action",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "reservation_id",
                "process_identity",
            ):
                if evidence[field] != parameters[field]:
                    raise ValueError(f"authority_service evidence {field} differs from its request.")
            outcome = evidence["outcome"]
            reason = evidence["reason"]
            if outcome not in _AUTHORITY_SERVICE_OUTCOMES or (
                (outcome == "observed_current" and reason is not None)
                or (outcome == "observed_stale" and reason not in _AUTHORITY_SERVICE_REASONS)
            ):
                raise ValueError("authority_service outcome and reason are invalid.")
            revisions = dict(_require_mapping(evidence["source_revisions"], "authority_service.source_revisions"))
            _require_exact_keys(
                revisions,
                frozenset({"task", "attempt_digest"}),
                "authority_service.source_revisions",
            )
            task_revision = revisions["task"]
            if task_revision is not None:
                revisions["task"] = _require_nonnegative_int(task_revision, "source_revisions.task")
            attempt_digest = revisions["attempt_digest"]
            if attempt_digest is not None and (
                not isinstance(attempt_digest, str) or not _SHA256_DIGEST.fullmatch(attempt_digest)
            ):
                raise ValueError("source_revisions.attempt_digest is invalid.")
            phase = evidence["attempt_phase"]
            if phase is not None and phase not in {
                "claimed",
                "starting",
                "running",
                "succeeded",
                "failed",
                "cancelled",
                "orphaned",
            }:
                raise ValueError("authority_service attempt_phase is invalid.")
            if evidence["authority_granted"] is not False:
                raise ValueError("read-only authority_service cannot grant authority.")
            if outcome == "observed_current" and (
                phase != "running" or revisions["task"] is None or revisions["attempt_digest"] is None
            ):
                raise ValueError("current authority_service evidence requires running versioned truth.")
            if not isinstance(evidence["local_effects"], list | tuple) or evidence["local_effects"]:
                raise ValueError("read-only authority_service cannot return local effects.")
            evidence["local_effects"] = []
            evidence["source_revisions"] = revisions
        elif request.operation_kind == "authority_renewal":
            _require_exact_keys(
                evidence,
                frozenset(
                    {
                        "outcome",
                        "reason",
                        "machine_name",
                        "task_id",
                        "attempt_id",
                        "attempt_number",
                        "fencing_token",
                        "reservation_id",
                        "process_identity",
                        "source_revisions",
                        "committed_revisions",
                        "lease_expires_at",
                        "renew_after_seconds",
                        "authority_granted",
                        "local_effects",
                    }
                ),
                "authority_renewal evidence",
            )
            parameters = request.parameters
            for field in (
                "machine_name",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "reservation_id",
                "process_identity",
            ):
                if evidence[field] != parameters[field]:
                    raise ValueError(f"authority_renewal evidence {field} differs from its request.")
            if evidence["source_revisions"] != request.source_revisions:
                raise ValueError("authority_renewal source revisions differ from its request.")
            outcome = evidence["outcome"]
            reason = evidence["reason"]
            if outcome not in _AUTHORITY_RENEWAL_OUTCOMES:
                raise ValueError("authority_renewal outcome is invalid.")
            if outcome in {"renewed", "not_required"} and reason is not None:
                raise ValueError("authority_renewal successful outcome cannot have a reason.")
            if outcome == "observed_stale" and reason not in _AUTHORITY_SERVICE_REASONS:
                raise ValueError("authority_renewal stale reason is invalid.")
            if outcome == "termination_requested" and reason != "termination_pending":
                raise ValueError("authority_renewal termination reason is invalid.")
            committed = dict(_require_mapping(evidence["committed_revisions"], "authority_renewal.committed_revisions"))
            _require_exact_keys(
                committed,
                frozenset({"task", "attempt_digest"}),
                "authority_renewal.committed_revisions",
            )
            if committed["task"] is not None:
                committed["task"] = _require_nonnegative_int(committed["task"], "committed_revisions.task")
            digest = committed["attempt_digest"]
            if digest is not None and (not isinstance(digest, str) or not _SHA256_DIGEST.fullmatch(digest)):
                raise ValueError("committed_revisions.attempt_digest is invalid.")
            if outcome != "observed_stale" and (committed["task"] is None or digest is None):
                raise ValueError("authority_renewal current outcome requires exact committed revisions.")
            expiry = evidence["lease_expires_at"]
            renew_after = evidence["renew_after_seconds"]
            if outcome == "renewed":
                _require_timestamp(expiry, "authority_renewal.lease_expires_at")
                if (
                    type(renew_after) not in {int, float}
                    or not math.isfinite(renew_after)
                    or not 0 < renew_after <= 86_400
                ):
                    raise ValueError("authority_renewal renew_after_seconds is invalid.")
            elif expiry is not None:
                raise ValueError("authority_renewal non-renewed outcome cannot have an expiry.")
            elif renew_after is not None:
                raise ValueError("authority_renewal non-renewed outcome cannot have a cadence.")
            if evidence["authority_granted"] is not False:
                raise ValueError("authority_renewal evidence cannot grant reusable authority.")
            if not isinstance(evidence["local_effects"], list | tuple) or evidence["local_effects"]:
                raise ValueError("authority_renewal worker cannot return local effects.")
            evidence["local_effects"] = []
            evidence["committed_revisions"] = committed
        elif request.operation_kind == "authority_orphan_recovery":
            _require_exact_keys(
                evidence,
                frozenset(
                    {
                        "outcome",
                        "reason",
                        "machine_name",
                        "task_id",
                        "attempt_id",
                        "attempt_number",
                        "fencing_token",
                        "reservation_id",
                        "process_identity",
                        "binding_signature",
                        "source_revisions",
                        "committed_revisions",
                        "recovered_fencing_token",
                        "lease_expires_at",
                        "authority_granted",
                        "local_effects",
                    }
                ),
                "authority_orphan_recovery evidence",
            )
            parameters = request.parameters
            for field in (
                "machine_name",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "reservation_id",
                "process_identity",
            ):
                if evidence[field] != parameters[field]:
                    raise ValueError(f"authority_orphan_recovery evidence {field} differs from its request.")
            if list(evidence["binding_signature"]) != list(parameters["binding_signature"]):
                raise ValueError("authority_orphan_recovery evidence binding_signature differs from its request.")
            outcome = evidence["outcome"]
            reason = evidence["reason"]
            if outcome not in _AUTHORITY_ORPHAN_RECOVERY_OUTCOMES:
                raise ValueError("authority_orphan_recovery outcome is invalid.")
            if (outcome == "stale" and reason not in _PROJECT_IO_STALE_REASONS) or (
                outcome != "stale" and reason is not None
            ):
                raise ValueError("authority_orphan_recovery reason is invalid.")
            source = _validate_observed_authority_revisions(
                evidence["source_revisions"], "authority_orphan_recovery.source_revisions"
            )
            committed = _validate_observed_authority_revisions(
                evidence["committed_revisions"], "authority_orphan_recovery.committed_revisions"
            )
            if outcome != "stale" and (
                source["task"] is None
                or source["attempt_digest"] is None
                or committed["task"] is None
                or committed["attempt_digest"] is None
            ):
                raise ValueError("recovered orphan evidence requires exact revisions.")
            token = evidence["recovered_fencing_token"]
            if outcome == "stale":
                if token is not None or evidence["lease_expires_at"] is not None:
                    raise ValueError("stale orphan recovery evidence cannot contain a target lease.")
            else:
                token = _require_nonnegative_int(token, "recovered_fencing_token", positive=True)
                if token <= parameters["fencing_token"]:
                    raise ValueError("recovered_fencing_token must advance the expired token.")
                _require_timestamp(evidence["lease_expires_at"], "authority_orphan_recovery.lease_expires_at")
            signature = evidence["binding_signature"]
            if (
                not isinstance(signature, list | tuple)
                or not 1 <= len(signature) <= 16
                or any(not isinstance(item, str) or not item or len(item) > 4096 for item in signature)
            ):
                raise ValueError("authority_orphan_recovery evidence binding_signature is invalid.")
            if evidence["authority_granted"] is not False:
                raise ValueError("orphan recovery cannot grant reusable authority.")
            if not isinstance(evidence["local_effects"], list | tuple) or evidence["local_effects"]:
                raise ValueError("orphan recovery cannot return local effects.")
            evidence["binding_signature"] = list(signature)
            evidence["local_effects"] = []
            evidence["source_revisions"] = source
            evidence["committed_revisions"] = committed
        elif request.operation_kind == "authority_termination_commit":
            parameters = request.parameters
            required = frozenset(
                {
                    "outcome",
                    "reason",
                    "machine_name",
                    "task_id",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "reservation_id",
                    "decision_id",
                    "decision_token",
                    "authority_outcome",
                    "decision_reason",
                    "process_identity",
                    "source_revisions",
                    "committed_revisions",
                    "shared_commitment",
                    "authority_granted",
                    "local_effects",
                }
            )
            _require_exact_keys(evidence, required, "authority_termination_commit evidence")
            for field in (
                "machine_name",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "reservation_id",
                "decision_id",
                "decision_token",
                "authority_outcome",
                "process_identity",
            ):
                if evidence[field] != parameters[field]:
                    raise ValueError(f"authority_termination_commit evidence {field} differs from its request.")
            if evidence["decision_reason"] != parameters["reason"]:
                raise ValueError("authority_termination_commit decision_reason differs from its request.")
            if evidence["source_revisions"] != request.source_revisions:
                raise ValueError("authority_termination_commit source revisions differ from its request.")
            outcome = evidence["outcome"]
            reason = evidence["reason"]
            if outcome not in {"committed", "already_committed", "stale"}:
                raise ValueError("authority_termination_commit outcome is invalid.")
            if (outcome == "stale" and reason not in _PROJECT_IO_STALE_REASONS) or (
                outcome != "stale" and reason is not None
            ):
                raise ValueError("authority_termination_commit reason is invalid.")
            committed = _validate_observed_authority_revisions(
                evidence["committed_revisions"], "authority_termination_commit.committed_revisions"
            )
            if outcome != "stale" and (committed["task"] is None or committed["attempt_digest"] is None):
                raise ValueError("committed termination evidence requires exact revisions.")
            expected_commitment = "committed" if outcome in {"committed", "already_committed"} else None
            if evidence["shared_commitment"] != expected_commitment:
                raise ValueError("authority_termination_commit shared_commitment is invalid.")
            if evidence["authority_granted"] is not False:
                raise ValueError("termination commit cannot grant reusable authority.")
            if not isinstance(evidence["local_effects"], list | tuple) or evidence["local_effects"]:
                raise ValueError("termination commit cannot return local effects.")
            evidence["local_effects"] = []
            evidence["committed_revisions"] = committed
        elif request.operation_kind == "authority_terminal_observe":
            _require_exact_keys(
                evidence,
                frozenset(
                    {
                        "outcome",
                        "reason",
                        "machine_name",
                        "task_id",
                        "attempt_id",
                        "attempt_number",
                        "fencing_token",
                        "reservation_id",
                        "process_identity",
                        "mode",
                        "task_phase",
                        "attempt_phase",
                        "attempt_result_reason",
                        "attempt_exit_code",
                        "execution_machine_name",
                        "reservation_machine_name",
                        "termination_result",
                        "cancel_requested",
                        "source_revisions",
                        "authority_granted",
                        "local_effects",
                    }
                ),
                "authority_terminal_observe evidence",
            )
            parameters = request.parameters
            for field in (
                "machine_name",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "process_identity",
                "mode",
            ):
                if evidence[field] != parameters[field]:
                    raise ValueError(f"authority_terminal_observe evidence {field} differs from its request.")
            outcome = evidence["outcome"]
            if outcome != "stale" and evidence["reservation_id"] != parameters["reservation_id"]:
                raise ValueError("authority_terminal_observe reservation_id differs from its request.")
            if evidence["reservation_id"] is not None:
                evidence["reservation_id"] = _require_identifier(
                    evidence["reservation_id"], "authority_terminal_observe.reservation_id"
                )
            if type(evidence["cancel_requested"]) is not bool:
                raise ValueError("authority_terminal_observe cancel_requested must be a boolean.")
            outcome = evidence["outcome"]
            reason = evidence["reason"]
            if outcome not in {"current", "historical_current", "already_terminal", "settled_terminal", "stale"}:
                raise ValueError("authority_terminal_observe outcome is invalid.")
            if (outcome == "stale" and reason not in _PROJECT_IO_STALE_REASONS) or (
                outcome != "stale" and reason is not None
            ):
                raise ValueError("authority_terminal_observe reason is invalid.")
            for field, choices in (
                ("task_phase", {"queued", "running", "succeeded", "failed", "cancelled", "blocked"}),
                ("attempt_phase", {"claimed", "starting", "running", "succeeded", "failed", "cancelled", "orphaned"}),
            ):
                phase = evidence[field]
                if phase is not None and phase not in choices:
                    raise ValueError(f"authority_terminal_observe {field} is invalid.")
            attempt_result_reason = evidence["attempt_result_reason"]
            if attempt_result_reason is not None:
                evidence["attempt_result_reason"] = _require_text(
                    attempt_result_reason,
                    "authority_terminal_observe.attempt_result_reason",
                    maximum=128,
                )
            if evidence["attempt_exit_code"] is not None and type(evidence["attempt_exit_code"]) is not int:
                raise ValueError("authority_terminal_observe.attempt_exit_code must be an integer or null.")
            for field in ("execution_machine_name", "reservation_machine_name"):
                machine = evidence[field]
                if machine is not None:
                    evidence[field] = _require_identifier(machine, f"authority_terminal_observe.{field}")
            terminal_result = evidence["termination_result"]
            if terminal_result is not None:
                evidence["termination_result"] = _require_text(
                    terminal_result, "authority_terminal_observe.termination_result", maximum=128
                )
            revisions = _validate_observed_authority_revisions(
                evidence["source_revisions"], "authority_terminal_observe.source_revisions"
            )
            if outcome in {"current", "historical_current", "settled_terminal"} and (
                revisions["task"] is None or revisions["attempt_digest"] is None
            ):
                raise ValueError(f"{outcome} terminal observation requires exact source revisions.")
            if outcome == "already_terminal" and (
                evidence["task_phase"] not in _PROJECT_IO_TERMINAL_PHASES
                or evidence["attempt_phase"] != evidence["task_phase"]
            ):
                raise ValueError("already_terminal evidence requires matching terminal Task and Attempt phases.")
            if outcome == "settled_terminal" and (
                evidence["task_phase"] is None
                or evidence["attempt_phase"] not in _PROJECT_IO_TERMINAL_PHASES
                or evidence["execution_machine_name"] != parameters["machine_name"]
                or evidence["reservation_machine_name"] != parameters["machine_name"]
            ):
                raise ValueError("settled_terminal evidence requires settled Task and Attempt machine identity.")
            if evidence["authority_granted"] is not False:
                raise ValueError("read-only terminal observation cannot grant authority.")
            if not isinstance(evidence["local_effects"], list | tuple) or evidence["local_effects"]:
                raise ValueError("read-only terminal observation cannot return local effects.")
            evidence["local_effects"] = []
            evidence["source_revisions"] = revisions
        elif request.operation_kind == "authority_terminal_publish":
            _require_exact_keys(
                evidence,
                frozenset(
                    {
                        "outcome",
                        "reason",
                        "machine_name",
                        "task_id",
                        "attempt_id",
                        "attempt_number",
                        "fencing_token",
                        "reservation_id",
                        "reservation_machine_name",
                        "process_identity",
                        "mode",
                        "phase",
                        "transition_reason",
                        "exit_code",
                        "termination_result",
                        "source_revisions",
                        "committed_revisions",
                        "lifecycle_event",
                        "transition_digest",
                        "authority_granted",
                        "local_effects",
                    }
                ),
                "authority_terminal_publish evidence",
            )
            parameters = request.parameters
            outcome = evidence["outcome"]
            for field in (
                "machine_name",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "process_identity",
                "mode",
                "phase",
                "exit_code",
                "termination_result",
                "transition_digest",
            ):
                if evidence[field] != parameters[field]:
                    raise ValueError(f"authority_terminal_publish evidence {field} differs from its request.")
            if evidence["transition_reason"] != parameters["reason"]:
                raise ValueError("authority_terminal_publish transition_reason differs from its request.")
            if outcome != "stale" and evidence["reservation_id"] != parameters["reservation_id"]:
                raise ValueError("authority_terminal_publish reservation_id differs from its request.")
            if evidence["reservation_id"] is not None:
                evidence["reservation_id"] = _require_identifier(
                    evidence["reservation_id"], "authority_terminal_publish.reservation_id"
                )
            if evidence["reservation_machine_name"] is not None:
                evidence["reservation_machine_name"] = _require_identifier(
                    evidence["reservation_machine_name"], "authority_terminal_publish.reservation_machine_name"
                )
            if evidence["source_revisions"] != request.source_revisions:
                raise ValueError("authority_terminal_publish source revisions differ from its request.")
            outcome = evidence["outcome"]
            reason = evidence["reason"]
            if outcome not in {
                "committed",
                "already_committed",
                "historical_committed",
                "historical_already_committed",
                "stale",
            }:
                raise ValueError("authority_terminal_publish outcome is invalid.")
            if (outcome == "stale" and reason not in _PROJECT_IO_STALE_REASONS) or (
                outcome != "stale" and reason is not None
            ):
                raise ValueError("authority_terminal_publish reason is invalid.")
            committed = _validate_observed_authority_revisions(
                evidence["committed_revisions"], "authority_terminal_publish.committed_revisions"
            )
            if outcome != "stale" and (committed["task"] is None or committed["attempt_digest"] is None):
                raise ValueError("committed terminal publication requires exact revisions.")
            event = evidence["lifecycle_event"]
            historical = outcome in {"historical_committed", "historical_already_committed"}
            if historical and (
                parameters["mode"] != "active" or parameters["termination_result"] is not None or event is not None
            ):
                raise ValueError("historical terminal publication cannot finalize Task lifecycle.")
            if outcome != "stale" and not historical and event is None:
                raise ValueError("committed terminal publication requires a lifecycle event.")
            if event is not None:
                event = _validate_terminal_lifecycle_event(event, "authority_terminal_publish.lifecycle_event")
                if (
                    event["task_id"] != parameters["task_id"]
                    or event["attempt_id"] != parameters["attempt_id"]
                    or event["attempt_number"] != parameters["attempt_number"]
                    or event["phase"] != parameters["phase"]
                    or event["reason"] != parameters["reason"]
                    or event["exit_code"] != parameters["exit_code"]
                    or event["task_revision"] != committed["task"]
                ):
                    raise ValueError("lifecycle event differs from the committed terminal transition.")
            if evidence["authority_granted"] is not False:
                raise ValueError("terminal publication cannot grant reusable authority.")
            if not isinstance(evidence["local_effects"], list | tuple) or evidence["local_effects"]:
                raise ValueError("terminal publication cannot return local effects.")
            evidence["local_effects"] = []
            evidence["committed_revisions"] = committed
            evidence["lifecycle_event"] = event
        elif request.operation_kind == "authority_running_publish":
            _require_exact_keys(
                evidence,
                frozenset(
                    {
                        "machine_name",
                        "task_id",
                        "attempt_id",
                        "attempt_number",
                        "fencing_token",
                        "reservation_id",
                        "process_identity",
                        "process_created_at",
                        "outcome",
                        "reason",
                        "transitioned_to_running",
                        "authority_granted",
                        "local_effects",
                    }
                ),
                "authority_running_publish evidence",
            )
            parameters = request.parameters
            evidence["machine_name"] = _require_identifier(
                evidence["machine_name"], "authority_running_publish evidence.machine_name"
            )
            evidence["task_id"] = _require_identifier(evidence["task_id"], "authority_running_publish evidence.task_id")
            evidence["attempt_id"] = _require_identifier(
                evidence["attempt_id"], "authority_running_publish evidence.attempt_id"
            )
            evidence["attempt_number"] = _require_nonnegative_int(
                evidence["attempt_number"], "authority_running_publish evidence.attempt_number", positive=True
            )
            evidence["fencing_token"] = _require_nonnegative_int(
                evidence["fencing_token"], "authority_running_publish evidence.fencing_token", positive=True
            )
            evidence["reservation_id"] = _require_identifier(
                evidence["reservation_id"], "authority_running_publish evidence.reservation_id"
            )
            evidence["process_created_at"] = _require_timestamp(
                evidence["process_created_at"], "authority_running_publish evidence.process_created_at"
            )
            for field in (
                "machine_name",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "reservation_id",
                "process_created_at",
            ):
                if evidence[field] != parameters[field]:
                    raise ValueError(f"authority_running_publish evidence {field} differs from its request.")
            evidence["process_identity"] = _validate_supervised_process_identity(
                evidence["process_identity"], "authority_running_publish evidence process_identity"
            )
            if evidence["process_identity"] != parameters["process_identity"]:
                raise ValueError("authority_running_publish evidence process_identity differs from its request.")
            if evidence["outcome"] != "processed" or evidence["reason"] is not None:
                raise ValueError("authority_running_publish outcome or reason is invalid.")
            if type(evidence["transitioned_to_running"]) is not bool:
                raise ValueError("authority_running_publish transitioned_to_running must be a boolean.")
            if evidence["authority_granted"] is not False:
                raise ValueError("running publication cannot grant reusable authority.")
            if not isinstance(evidence["local_effects"], list | tuple) or evidence["local_effects"]:
                raise ValueError("running publication cannot return local effects.")
            evidence["local_effects"] = []
        else:
            raise ValueError("completed result operation is unsupported.")
    elif status == "retryable_error":
        if set(evidence) not in (set(), {"exception_type"}):
            raise ValueError("retryable_error evidence has unknown fields.")
        if "exception_type" in evidence and (
            not isinstance(evidence["exception_type"], str) or not _EXCEPTION_TYPE.fullmatch(evidence["exception_type"])
        ):
            raise ValueError("exception_type evidence is invalid.")
    elif evidence:
        raise ValueError(f"{status} results must not carry evidence.")
    return evidence


def _validate_activation_consumer_rejection(evidence: Mapping[str, Any]) -> None:
    fields = {"outcome", "acknowledgement", "reason"}
    reasons = {"binding_fence", "process_fence"}
    if evidence["outcome"] == "retired":
        fields.add("retired_at")
        reasons = {ACTIVATION_CONSUMER_GENERATION_RETIRED}
    _require_exact_keys(evidence, frozenset(fields), "consumer rejection")
    if evidence["acknowledgement"] is not None or evidence["reason"] not in reasons:
        raise ValueError("activation consumer rejection evidence is invalid.")
    if evidence["outcome"] == "retired":
        _require_timestamp(evidence["retired_at"], "retired_at")
