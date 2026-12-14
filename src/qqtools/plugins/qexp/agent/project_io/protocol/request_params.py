"""Request parameter validation for Project I/O records."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, Mapping

from ....runtime.submission_control_continuation import submission_control_continuation
from ...group_service_transport import (
    validate_group_service_advance_parameters,
    validate_group_service_probe_parameters,
)
from ...progress_transport import progress_context
from ...recovery_transport import (
    legacy_capture_parameters,
    legacy_scan_parameters,
    recovery_completion_parameters,
    recovery_generation_parameters,
    source_hold_parameters,
)
from . import quiescence, scheduler
from .fields import _require_exact_keys, _require_identifier, _require_nonnegative_int, _require_text
from .records import (
    _EVENT_ID,
    _HEX_ID,
    _OFFER_FIELDS,
    _PROJECT_IO_TERMINAL_MODES,
    _PROJECT_IO_TERMINAL_PHASES,
    _SHA256_DIGEST,
    _json_copy,
    _require_mapping,
    _require_timestamp,
    _validate_activation_checkpoint,
    _validate_activation_epoch,
    _validate_candidate,
    _validate_claim_identity,
    _validate_reservation_identity,
    _validate_supervised_process_identity,
    authority_terminal_transition_digest,
)


def _bounded_json_value(value: object, label: str, *, depth: int = 0) -> Any:
    """Copy a small JSON value while rejecting objects with unbounded shape."""
    if depth > 8:
        raise ValueError(f"{label} is nested too deeply.")
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        if abs(value) > 9_223_372_036_854_775_807:
            raise ValueError(f"{label} integer is out of range.")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{label} number must be finite.")
        return value
    if isinstance(value, str):
        if len(value) > 4096 or "\x00" in value:
            raise ValueError(f"{label} text is invalid.")
        return value
    if isinstance(value, Mapping):
        if len(value) > 128:
            raise ValueError(f"{label} object has too many fields.")
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key or len(key) > 128 or "\x00" in key:
                raise ValueError(f"{label} object key is invalid.")
            normalized[key] = _bounded_json_value(item, label, depth=depth + 1)
        return normalized
    if isinstance(value, list | tuple):
        if len(value) > 4096:
            raise ValueError(f"{label} array has too many items.")
        return [_bounded_json_value(item, label, depth=depth + 1) for item in value]
    raise ValueError(f"{label} must contain only bounded JSON data.")


def _validate_machine_reservation(value: object) -> dict[str, Any]:
    """Project only bounded advisory identity fields from one local reservation."""
    reservation = _require_mapping(value, "machine snapshot reservation")
    reservation_id = _require_identifier(reservation.get("reservation_id"), "reservation.reservation_id")
    project_id_value = reservation.get("project_id")
    project_id = (
        _require_identifier(project_id_value, "reservation.project_id") if project_id_value is not None else None
    )
    gpu_ids_value = reservation.get("gpu_ids", [])
    if (
        not isinstance(gpu_ids_value, list | tuple)
        or len(gpu_ids_value) > 4096
        or any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in gpu_ids_value)
        or len(set(gpu_ids_value)) != len(gpu_ids_value)
    ):
        raise ValueError("reservation.gpu_ids is invalid.")
    state = reservation.get("state")
    if state not in ("active", "provisional"):
        raise ValueError("reservation.state is invalid.")
    nullable_identifiers: dict[str, str | None] = {}
    for field in ("group_name", "machine_name", "task_id", "attempt_id"):
        item = reservation.get(field)
        nullable_identifiers[field] = _require_identifier(item, f"reservation.{field}") if item is not None else None
    admission_value = reservation.get("admission")
    admission = None if admission_value is None else _bounded_json_value(admission_value, "reservation.admission")
    if admission is not None and not isinstance(admission, dict):
        raise ValueError("reservation.admission must be an object or null.")
    return {
        "reservation_id": reservation_id,
        "project_id": project_id,
        **nullable_identifiers,
        "gpu_ids": list(gpu_ids_value),
        "state": state,
        "admission": admission,
    }


def _validate_offer(value: object) -> dict[str, Any]:
    offer = dict(_require_mapping(value, "executor-owned offer"))
    _require_exact_keys(offer, _OFFER_FIELDS, "executor-owned offer")
    for field in ("offer_id", "acquisition_id", "reservation_id"):
        identifier = _require_text(offer[field], f"offer.{field}", maximum=16)
        if not re.fullmatch(r"[0-9a-f]{16}", identifier):
            raise ValueError(f"offer.{field} must be a lowercase 16-character hexadecimal ID.")
    for field in ("executor_epoch", "request_id"):
        identifier = _require_text(offer[field], f"offer.{field}", maximum=32)
        if not _HEX_ID.fullmatch(identifier):
            raise ValueError(f"offer.{field} must be a lowercase 32-character hexadecimal ID.")
    for field in ("project_id", "registration_generation", "task_id", "attempt_id"):
        offer[field] = _require_identifier(offer[field], f"offer.{field}")
    offer["shared_root"] = _require_text(offer["shared_root"], "offer.shared_root", maximum=4096)
    root = Path(offer["shared_root"])
    if not root.is_absolute() or os.path.normpath(offer["shared_root"]) != offer["shared_root"]:
        raise ValueError("offer.shared_root must already be absolute and normalized.")
    if offer["lane"] not in {"gpu", "cpu"}:
        raise ValueError("offer.lane is invalid.")
    offer["attempt_number"] = _require_nonnegative_int(offer["attempt_number"], "offer.attempt_number", positive=True)
    offer["fencing_token"] = _require_nonnegative_int(offer["fencing_token"], "offer.fencing_token", positive=True)
    gpu_ids = offer["gpu_ids"]
    if (
        not isinstance(gpu_ids, list | tuple)
        or len(gpu_ids) > 4096
        or any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in gpu_ids)
        or len(set(gpu_ids)) != len(gpu_ids)
    ):
        raise ValueError("offer.gpu_ids is invalid.")
    offer["gpu_ids"] = list(gpu_ids)
    offer["cpu_slots"] = _require_nonnegative_int(offer["cpu_slots"], "offer.cpu_slots")
    if offer["offer_id"] != offer["reservation_id"]:
        raise ValueError("offer_id must equal reservation_id in protocol version 1.")
    if (offer["lane"] == "gpu") != (offer["cpu_slots"] == 0) or (offer["lane"] == "cpu") != (not gpu_ids):
        raise ValueError("offer resource counts do not match its lane.")
    if offer["attempt_id"] != f"{offer['task_id']}-attempt-{offer['attempt_number']}":
        raise ValueError("offer attempt identity is inconsistent.")
    if offer["group_name"] is not None:
        offer["group_name"] = _require_identifier(offer["group_name"], "offer.group_name")
    for field in ("group_dispatch_epoch", "group_worker_set_epoch", "worker_state_epoch"):
        item = offer[field]
        if item is not None:
            offer[field] = _require_nonnegative_int(item, f"offer.{field}")
    role = offer["worker_scheduling_role"]
    if role is not None and role not in {"primary", "borrow"}:
        raise ValueError("offer.worker_scheduling_role is invalid.")
    limit = offer["gpu_limit_gpus"]
    if limit is not None:
        offer["gpu_limit_gpus"] = _require_nonnegative_int(limit, "offer.gpu_limit_gpus", positive=True)
    if type(offer["admitted_as_borrow"]) is not bool:
        raise ValueError("offer.admitted_as_borrow must be a boolean.")
    if offer["admitted_as_borrow"] != (role == "borrow"):
        raise ValueError("offer borrow admission differs from its Worker role.")
    return offer


def _request_parameters(operation_kind: str, value: object) -> dict[str, Any]:
    parameters = dict(_require_mapping(value, f"{operation_kind} parameters"))
    if operation_kind == "idle_decision_guard":
        _require_exact_keys(parameters, frozenset(), "idle_decision_guard parameters")
    elif operation_kind == "validate_binding":
        _require_exact_keys(parameters, frozenset({"machine_name"}), "validate_binding parameters")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "registration_renew":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "renewal_horizon_seconds"}),
            "registration_renew parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        horizon = parameters["renewal_horizon_seconds"]
        if (
            type(horizon) not in {int, float}
            or (type(horizon) is float and not math.isfinite(horizon))
            or horizon < 0
            or horizon > 86_400
        ):
            raise ValueError("renewal_horizon_seconds is invalid.")
    elif operation_kind == "upgrade_service":
        _require_exact_keys(parameters, frozenset({"machine_name"}), "upgrade_service parameters")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind in {"observation_service", "recovery_admission"}:
        _require_exact_keys(parameters, frozenset({"machine_name"}), f"{operation_kind} parameters")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "group_service_probe":
        parameters = validate_group_service_probe_parameters(parameters)
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "group_service_advance":
        parameters = validate_group_service_advance_parameters(parameters)
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "recovery_source_hold":
        parameters = source_hold_parameters(parameters)
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind in {"recovery_source_release", "recovery_group_authority"}:
        parameters = recovery_completion_parameters(parameters)
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "recovery_capture_transition":
        parameters = recovery_generation_parameters(parameters)
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "legacy_capture_read":
        parameters = legacy_capture_parameters(parameters)
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "legacy_capture_scan":
        parameters = legacy_scan_parameters(parameters)
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "progress_projection":
        _require_exact_keys(parameters, frozenset({"machine_name", "context", "projection"}), "progress parameters")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["context"] = progress_context(parameters["context"])
        if parameters["context"]["machine_name"] != parameters["machine_name"]:
            raise ValueError("progress producer belongs to another machine")
    elif operation_kind == "submission_control_service":
        _require_exact_keys(
            parameters, frozenset({"machine_name", "continuation"}), "submission_control_service parameters"
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        if not isinstance(parameters["continuation"], Mapping):
            raise ValueError("Submission-control continuation must be an object.")
        parameters["continuation"] = submission_control_continuation(parameters["continuation"])
    elif operation_kind == "activation_observe":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "replay_epoch", "replay_sequence"}),
            "activation_observe parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        replay_epoch = parameters["replay_epoch"]
        if replay_epoch is not None:
            replay_epoch = _validate_activation_epoch(replay_epoch, "activation_observe.replay_epoch")
        replay_sequence = _require_nonnegative_int(
            parameters["replay_sequence"],
            "activation_observe.replay_sequence",
        )
        if replay_epoch is None and replay_sequence != 0:
            raise ValueError("activation_observe replay_sequence requires replay_epoch.")
        parameters["replay_epoch"] = replay_epoch
        parameters["replay_sequence"] = replay_sequence
    elif operation_kind == "activation_consumer_register":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "process_fence"}),
            "activation_consumer_register parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["process_fence"] = _require_identifier(parameters["process_fence"], "process_fence")
    elif operation_kind == "activation_consumer_ack":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "process_fence", "epoch", "sequence", "reconstructed_floor", "require_current"}),
            "activation_consumer_ack parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["process_fence"] = _require_identifier(parameters["process_fence"], "process_fence")
        parameters["epoch"] = _validate_activation_epoch(parameters["epoch"], "activation_consumer_ack.epoch")
        sequence = _require_nonnegative_int(
            parameters["sequence"],
            "activation_consumer_ack.sequence",
            positive=True,
        )
        floor = parameters["reconstructed_floor"]
        if floor is not None:
            floor = _require_nonnegative_int(
                floor,
                "activation_consumer_ack.reconstructed_floor",
                positive=True,
            )
            if floor > sequence:
                raise ValueError("activation_consumer_ack.reconstructed_floor exceeds sequence.")
        parameters["reconstructed_floor"] = floor
        if type(parameters["require_current"]) is not bool:
            raise ValueError("activation_consumer_ack.require_current must be a boolean.")
    elif operation_kind == "activation_consumer_retire":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name"}),
            "activation_consumer_retire parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind == "scheduling_readiness_publish":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "process_fence", "activation", "retired_at", "recovery_reason", "probe_state"}),
            "scheduling_readiness_publish parameters",
        )
        for field in ("machine_name", "process_fence"):
            parameters[field] = _require_identifier(parameters[field], field)
        if parameters["probe_state"] is not None:
            raw_ps = parameters["probe_state"]
            if isinstance(raw_ps, Mapping) and raw_ps.get("scheduling_model") == "ranked_queue_v1":
                _require_exact_keys(
                    raw_ps,
                    frozenset({"scheduling_model", "continuation"}),
                    "ranked scheduling_readiness_publish probe_state",
                )
                parameters["probe_state"] = _json_copy(raw_ps)
            elif quiescence.is_initial_empty_legacy_probe_state(raw_ps):
                # QQTOOLS-COMPAT-0037: Accept initial empty legacy probe_state from v1.4.6 controller.
                parameters["probe_state"] = _json_copy(raw_ps)
            else:
                raise ValueError("scheduling_readiness_publish probe_state must use ranked_queue_v1.")
        if parameters["retired_at"] is not None:
            parameters["retired_at"] = _require_timestamp(parameters["retired_at"], "retired_at")
        if parameters["recovery_reason"] not in {
            None,
            "recovery_waiting_precheck",
            "recovery_precheck_failed",
            "recovery_waiting_enable",
            "recovery_verifying",
        }:
            raise ValueError("scheduling_readiness_publish.recovery_reason is invalid.")
        if parameters["activation"] is not None:
            activation = dict(_require_mapping(parameters["activation"], "scheduling_readiness_publish.activation"))
            _require_exact_keys(activation, frozenset({"checkpoint"}), "scheduling_readiness_publish.activation")
            if activation["checkpoint"] is not None:
                activation["checkpoint"] = _validate_activation_checkpoint(activation["checkpoint"], "checkpoint")
            parameters["activation"] = activation
    elif operation_kind == "authority_service":
        _require_exact_keys(
            parameters,
            frozenset(
                {
                    "machine_name",
                    "service_action",
                    "task_id",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "reservation_id",
                    "process_identity",
                }
            ),
            "authority_service parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        if parameters["service_action"] != "observe_current_attempt":
            raise ValueError("authority_service service_action is unsupported.")
        parameters["task_id"] = _require_identifier(parameters["task_id"], "task_id")
        parameters["attempt_id"] = _require_identifier(parameters["attempt_id"], "attempt_id")
        parameters["attempt_number"] = _require_nonnegative_int(
            parameters["attempt_number"], "attempt_number", positive=True
        )
        parameters["fencing_token"] = _require_nonnegative_int(
            parameters["fencing_token"], "fencing_token", positive=True
        )
        reservation_id = parameters["reservation_id"]
        if reservation_id is not None:
            parameters["reservation_id"] = _require_identifier(reservation_id, "reservation_id")
        if parameters["attempt_id"] != f"{parameters['task_id']}-attempt-{parameters['attempt_number']}":
            raise ValueError("authority_service Attempt identity is inconsistent.")
        parameters["process_identity"] = _validate_supervised_process_identity(
            parameters["process_identity"], "authority_service process_identity"
        )
    elif operation_kind == "authority_renewal":
        _require_exact_keys(
            parameters,
            frozenset(
                {
                    "machine_name",
                    "task_id",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "reservation_id",
                    "process_identity",
                }
            ),
            "authority_renewal parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["task_id"] = _require_identifier(parameters["task_id"], "task_id")
        parameters["attempt_id"] = _require_identifier(parameters["attempt_id"], "attempt_id")
        parameters["attempt_number"] = _require_nonnegative_int(
            parameters["attempt_number"], "attempt_number", positive=True
        )
        parameters["fencing_token"] = _require_nonnegative_int(
            parameters["fencing_token"], "fencing_token", positive=True
        )
        if parameters["attempt_id"] != f"{parameters['task_id']}-attempt-{parameters['attempt_number']}":
            raise ValueError("authority_renewal Attempt identity is inconsistent.")
        reservation_id = parameters["reservation_id"]
        if reservation_id is not None:
            parameters["reservation_id"] = _require_identifier(reservation_id, "reservation_id")
        parameters["process_identity"] = _validate_supervised_process_identity(
            parameters["process_identity"], "authority_renewal process_identity"
        )
    elif operation_kind == "authority_orphan_recovery":
        parameters.setdefault("replay_only", False)
        _require_exact_keys(
            parameters,
            frozenset(
                {
                    "machine_name",
                    "task_id",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "reservation_id",
                    "process_identity",
                    "binding_signature",
                    "replay_only",
                }
            ),
            "authority_orphan_recovery parameters",
        )
        if type(parameters["replay_only"]) is not bool:
            raise ValueError("authority_orphan_recovery replay_only must be a boolean.")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["task_id"] = _require_identifier(parameters["task_id"], "task_id")
        parameters["attempt_id"] = _require_identifier(parameters["attempt_id"], "attempt_id")
        parameters["attempt_number"] = _require_nonnegative_int(
            parameters["attempt_number"], "attempt_number", positive=True
        )
        parameters["fencing_token"] = _require_nonnegative_int(
            parameters["fencing_token"], "fencing_token", positive=True
        )
        if parameters["attempt_id"] != f"{parameters['task_id']}-attempt-{parameters['attempt_number']}":
            raise ValueError("authority_orphan_recovery Attempt identity is inconsistent.")
        reservation_id = parameters["reservation_id"]
        if reservation_id is not None:
            parameters["reservation_id"] = _require_identifier(reservation_id, "reservation_id")
        parameters["process_identity"] = _validate_supervised_process_identity(
            parameters["process_identity"], "authority_orphan_recovery process_identity"
        )
        signature = parameters["binding_signature"]
        if (
            not isinstance(signature, list | tuple)
            or not 1 <= len(signature) <= 16
            or any(not isinstance(item, str) or not item or len(item) > 4096 or "\x00" in item for item in signature)
        ):
            raise ValueError("authority_orphan_recovery binding_signature is invalid.")
        parameters["binding_signature"] = list(signature)
    elif operation_kind == "authority_termination_commit":
        required = frozenset(
            {
                "machine_name",
                "task_id",
                "attempt_id",
                "attempt_number",
                "fencing_token",
                "reservation_id",
                "decision_id",
                "decision_token",
                "authority_outcome",
                "reason",
                "process_identity",
            }
        )
        _require_exact_keys(parameters, required, "authority_termination_commit parameters")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["task_id"] = _require_identifier(parameters["task_id"], "task_id")
        parameters["attempt_id"] = _require_identifier(parameters["attempt_id"], "attempt_id")
        parameters["attempt_number"] = _require_nonnegative_int(
            parameters["attempt_number"], "attempt_number", positive=True
        )
        parameters["fencing_token"] = _require_nonnegative_int(
            parameters["fencing_token"], "fencing_token", positive=True
        )
        if parameters["attempt_id"] != f"{parameters['task_id']}-attempt-{parameters['attempt_number']}":
            raise ValueError("authority_termination_commit Attempt identity is inconsistent.")
        reservation_id = parameters["reservation_id"]
        if reservation_id is not None:
            parameters["reservation_id"] = _require_identifier(reservation_id, "reservation_id")
        parameters["decision_id"] = _require_identifier(parameters["decision_id"], "decision_id")
        parameters["decision_token"] = _require_nonnegative_int(
            parameters["decision_token"], "decision_token", positive=True
        )
        if parameters["decision_token"] != parameters["fencing_token"]:
            raise ValueError("authority_termination_commit decision_token differs from fencing_token.")
        parameters["authority_outcome"] = _require_text(
            parameters["authority_outcome"], "authority_outcome", maximum=128
        )
        parameters["reason"] = _require_text(parameters["reason"], "reason", maximum=256)
        parameters["process_identity"] = _validate_supervised_process_identity(
            parameters["process_identity"], "authority_termination_commit process_identity"
        )
    elif operation_kind == "authority_terminal_observe":
        _require_exact_keys(
            parameters,
            frozenset(
                {
                    "machine_name",
                    "task_id",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "reservation_id",
                    "process_identity",
                    "mode",
                }
            ),
            "authority_terminal_observe parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["task_id"] = _require_identifier(parameters["task_id"], "task_id")
        parameters["attempt_id"] = _require_identifier(parameters["attempt_id"], "attempt_id")
        parameters["attempt_number"] = _require_nonnegative_int(
            parameters["attempt_number"], "attempt_number", positive=True
        )
        parameters["fencing_token"] = _require_nonnegative_int(
            parameters["fencing_token"], "fencing_token", positive=True
        )
        if parameters["attempt_id"] != f"{parameters['task_id']}-attempt-{parameters['attempt_number']}":
            raise ValueError("authority_terminal_observe Attempt identity is inconsistent.")
        reservation_id = parameters["reservation_id"]
        if reservation_id is not None:
            parameters["reservation_id"] = _require_identifier(reservation_id, "reservation_id")
        parameters["process_identity"] = _validate_supervised_process_identity(
            parameters["process_identity"], "authority_terminal_observe process_identity"
        )
        if parameters["mode"] not in _PROJECT_IO_TERMINAL_MODES:
            raise ValueError("authority_terminal_observe mode is invalid.")
    elif operation_kind == "authority_terminal_publish":
        _require_exact_keys(
            parameters,
            frozenset(
                {
                    "machine_name",
                    "task_id",
                    "attempt_id",
                    "attempt_number",
                    "fencing_token",
                    "reservation_id",
                    "process_identity",
                    "mode",
                    "phase",
                    "reason",
                    "exit_code",
                    "termination_result",
                    "transition_digest",
                }
            ),
            "authority_terminal_publish parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["task_id"] = _require_identifier(parameters["task_id"], "task_id")
        parameters["attempt_id"] = _require_identifier(parameters["attempt_id"], "attempt_id")
        parameters["attempt_number"] = _require_nonnegative_int(
            parameters["attempt_number"], "attempt_number", positive=True
        )
        parameters["fencing_token"] = _require_nonnegative_int(
            parameters["fencing_token"], "fencing_token", positive=True
        )
        if parameters["attempt_id"] != f"{parameters['task_id']}-attempt-{parameters['attempt_number']}":
            raise ValueError("authority_terminal_publish Attempt identity is inconsistent.")
        reservation_id = parameters["reservation_id"]
        if reservation_id is not None:
            parameters["reservation_id"] = _require_identifier(reservation_id, "reservation_id")
        parameters["process_identity"] = _validate_supervised_process_identity(
            parameters["process_identity"], "authority_terminal_publish process_identity"
        )
        if parameters["mode"] not in _PROJECT_IO_TERMINAL_MODES:
            raise ValueError("authority_terminal_publish mode is invalid.")
        if parameters["phase"] not in _PROJECT_IO_TERMINAL_PHASES:
            raise ValueError("authority_terminal_publish phase is invalid.")
        parameters["reason"] = _require_text(parameters["reason"], "reason", maximum=256)
        exit_code = parameters["exit_code"]
        if exit_code is not None and type(exit_code) is not int:
            raise ValueError("authority_terminal_publish exit_code must be an integer or null.")
        termination_result = parameters["termination_result"]
        if termination_result is not None:
            parameters["termination_result"] = _require_text(termination_result, "termination_result", maximum=128)
        digest = _require_text(parameters["transition_digest"], "transition_digest", maximum=64)
        if not _SHA256_DIGEST.fullmatch(digest):
            raise ValueError("transition_digest must be a lowercase 64-character hexadecimal digest.")
        parameters["transition_digest"] = digest
        computed_digest = authority_terminal_transition_digest(
            mode=parameters["mode"],
            task_id=parameters["task_id"],
            attempt_id=parameters["attempt_id"],
            attempt_number=parameters["attempt_number"],
            fencing_token=parameters["fencing_token"],
            machine_name=parameters["machine_name"],
            reservation_id=parameters["reservation_id"],
            process_identity=parameters["process_identity"],
            phase=parameters["phase"],
            reason=parameters["reason"],
            exit_code=parameters["exit_code"],
            termination_result=parameters["termination_result"],
        )
        if digest != computed_digest:
            raise ValueError("transition_digest differs from the canonical terminal transition.")
    elif operation_kind == "authority_running_publish":
        _require_exact_keys(
            parameters,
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
                }
            ),
            "authority_running_publish parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["task_id"] = _require_identifier(parameters["task_id"], "task_id")
        parameters["attempt_id"] = _require_identifier(parameters["attempt_id"], "attempt_id")
        parameters["attempt_number"] = _require_nonnegative_int(
            parameters["attempt_number"], "attempt_number", positive=True
        )
        parameters["fencing_token"] = _require_nonnegative_int(
            parameters["fencing_token"], "fencing_token", positive=True
        )
        parameters["reservation_id"] = _require_identifier(parameters["reservation_id"], "reservation_id")
        if parameters["attempt_id"] != f"{parameters['task_id']}-attempt-{parameters['attempt_number']}":
            raise ValueError("authority_running_publish Attempt identity is inconsistent.")
        parameters["process_identity"] = _validate_supervised_process_identity(
            parameters["process_identity"], "authority_running_publish process_identity"
        )
        parameters["process_created_at"] = _require_timestamp(parameters["process_created_at"], "process_created_at")
    elif operation_kind in scheduler.OPERATIONS:
        scheduler.validate_parameters(operation_kind, parameters)
    elif operation_kind == "maintenance_descriptor_advance":
        _require_exact_keys(parameters, frozenset({"machine_name"}), "maintenance_descriptor_advance parameters")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    elif operation_kind in quiescence.OPERATIONS:
        quiescence.validate_parameters(operation_kind, parameters)
    elif operation_kind == "scheduler_verify_primary_emptiness":
        _require_exact_keys(
            parameters,
            frozenset({"lane", "round_id", "targets"}),
            "scheduler_verify_primary_emptiness parameters",
        )
        if parameters["lane"] not in {"gpu", "cpu"}:
            raise ValueError("primary emptiness verification lane is invalid.")
        if not isinstance(parameters["round_id"], str) or re.fullmatch(r"[0-9a-f]{32}", parameters["round_id"]) is None:
            raise ValueError("primary emptiness verification round_id is invalid.")
        targets = parameters["targets"]
        if not isinstance(targets, list | tuple) or not targets or len(targets) > 256:
            raise ValueError("primary emptiness verification targets must be a bounded non-empty list.")
        validated_targets: list[dict[str, Any]] = []
        for item in targets:
            entry = dict(_require_mapping(item, "primary emptiness verification target"))
            if entry.get("scheduling_model") != "ranked_queue_v1":
                raise ValueError(
                    "primary emptiness verification target must declare scheduling_model='ranked_queue_v1'."
                )
            _require_exact_keys(
                entry,
                frozenset(
                    {
                        "scheduling_model",
                        "project_id",
                        "shared_root",
                        "machine_name",
                        "index_revision",
                        "rebuild_generation",
                        "owners_revision",
                        "owners_digest",
                        "groups_digest",
                        "activation_epoch",
                        "activation_sequence",
                    }
                ),
                "ranked primary emptiness verification target",
            )
            entry["project_id"] = _require_identifier(entry["project_id"], "project_id")
            if not isinstance(entry["shared_root"], str) or not entry["shared_root"]:
                raise ValueError("primary emptiness verification shared_root is invalid.")
            entry["machine_name"] = _require_identifier(entry["machine_name"], "machine_name")
            for int_field in ("index_revision", "rebuild_generation", "owners_revision"):
                _require_nonnegative_int(entry[int_field], int_field)
            for digest_field in ("owners_digest", "groups_digest"):
                if not isinstance(entry[digest_field], str):
                    raise ValueError(f"primary emptiness verification {digest_field} is invalid.")
            if entry["activation_epoch"] is not None:
                entry["activation_epoch"] = _validate_activation_epoch(
                    entry["activation_epoch"], "primary emptiness verification activation_epoch"
                )
            if entry["activation_sequence"] is not None:
                _require_nonnegative_int(entry["activation_sequence"], "activation_sequence")
            if (entry["activation_epoch"] is None) != (entry["activation_sequence"] is None):
                raise ValueError("primary emptiness verification activation epoch and sequence must pair.")
            validated_targets.append(entry)
        parameters["targets"] = validated_targets
    elif operation_kind == "scheduler_primary_probe":
        required_primary = frozenset(
            {
                "machine_name",
                "lane",
                "round_id",
                "phase",
                "capacity_digest",
                "visible_capacity",
                "free_capacity",
                "group_gpu_usage",
                "probe_state",
            }
        )
        allowed_primary = required_primary | quiescence.OPTIONAL_CAPACITY_FIELDS
        if not required_primary.issubset(parameters) or not set(parameters).issubset(allowed_primary):
            raise ValueError("scheduler_primary_probe parameters have missing or unknown fields.")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        if parameters["lane"] not in {"gpu", "cpu"} or parameters["phase"] not in {"scan", "verify"}:
            raise ValueError("primary probe lane or phase is invalid.")
        if not isinstance(parameters["round_id"], str) or re.fullmatch(r"[0-9a-f]{32}", parameters["round_id"]) is None:
            raise ValueError("primary probe round_id is invalid.")
        if (
            not isinstance(parameters["capacity_digest"], str)
            or re.fullmatch(r"[0-9a-f]{64}", parameters["capacity_digest"]) is None
        ):
            raise ValueError("primary probe capacity_digest is invalid.")
        for field in ("visible_capacity", "free_capacity"):
            parameters[field] = _require_nonnegative_int(parameters[field], field)
            if parameters[field] > 4096:
                raise ValueError("primary probe capacity exceeds its bound.")
        if parameters["free_capacity"] > parameters["visible_capacity"]:
            raise ValueError("primary probe free capacity exceeds visible capacity.")
        usage = dict(_require_mapping(parameters["group_gpu_usage"], "group_gpu_usage"))
        if len(usage) > 256:
            raise ValueError("primary probe group usage exceeds its bound.")
        for key, count in usage.items():
            _require_identifier(key, "group_gpu_usage group")
            if _require_nonnegative_int(count, "group_gpu_usage count") > 4096:
                raise ValueError("primary probe group usage count exceeds its bound.")
        parameters["group_gpu_usage"] = usage
        raw_ps = parameters["probe_state"]
        if isinstance(raw_ps, Mapping) and raw_ps.get("scheduling_model") == "ranked_queue_v1":
            parameters["probe_state"] = _json_copy(raw_ps)
        elif quiescence.is_initial_empty_legacy_probe_state(raw_ps):
            # QQTOOLS-COMPAT-0037: Accept initial empty legacy probe_state on slice 1 from v1.4.6 controller.
            parameters["probe_state"] = _json_copy(raw_ps)
        elif raw_ps is not None:
            raise ValueError("scheduler_primary_probe probe_state must use ranked_queue_v1.")
        quiescence.validate_optional_capacity_params(parameters)
    elif operation_kind == "scheduler_observe":
        required_obs = frozenset({"machine_name", "lane", "admission_role"})
        # QQTOOLS-COMPAT-0037: Optional cursor_namespace accepted from v1.4.6 controller.
        optional_obs = (
            frozenset({"free_capacity", "group_gpu_usage", "ranked_continuation", "cursor_namespace"})
            | quiescence.OPTIONAL_CAPACITY_FIELDS
        )
        if not required_obs.issubset(parameters) or not set(parameters).issubset(required_obs | optional_obs):
            raise ValueError("scheduler_observe parameters have missing or unknown fields.")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        if parameters["lane"] not in {"gpu", "cpu"}:
            raise ValueError("scheduler_observe lane is invalid.")
        if parameters["admission_role"] not in {"primary", "borrow"}:
            raise ValueError("scheduler_observe admission_role is invalid.")
        if "cursor_namespace" in parameters and parameters["cursor_namespace"] is not None:
            parameters["cursor_namespace"] = _require_identifier(parameters["cursor_namespace"], "cursor_namespace")
        if "free_capacity" in parameters and parameters["free_capacity"] is not None:
            parameters["free_capacity"] = _require_nonnegative_int(parameters["free_capacity"], "free_capacity")
        quiescence.validate_optional_capacity_params(parameters)
    elif operation_kind == "scheduler_claim":
        required_claim = frozenset({"machine_name", "lane", "admission_role", "candidate", "offer"})
        # QQTOOLS-COMPAT-0037: Optional "cursor": None accepted from v1.4.6 controller.
        optional_claim = frozenset({"cursor", "group_gpu_usage"}) | quiescence.OPTIONAL_CAPACITY_FIELDS
        if not required_claim.issubset(parameters) or not set(parameters).issubset(required_claim | optional_claim):
            raise ValueError("scheduler_claim parameters have missing or unknown fields.")
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        if parameters["lane"] not in {"gpu", "cpu"}:
            raise ValueError("scheduler_claim lane is invalid.")
        if parameters["admission_role"] not in {"primary", "borrow"}:
            raise ValueError("scheduler_claim admission_role is invalid.")
        if "group_gpu_usage" in parameters and parameters["group_gpu_usage"] is not None:
            usage = dict(_require_mapping(parameters["group_gpu_usage"], "group_gpu_usage"))
            if len(usage) > 256:
                raise ValueError("scheduler_claim group usage exceeds its bound.")
            for key, count in usage.items():
                _require_identifier(key, "group_gpu_usage group")
                if _require_nonnegative_int(count, "group_gpu_usage count") > 4096:
                    raise ValueError("scheduler_claim group usage count exceeds its bound.")
            parameters["group_gpu_usage"] = usage
        quiescence.validate_optional_capacity_params(parameters)
        parameters["candidate"] = _validate_candidate(parameters["candidate"])
        parameters["offer"] = _validate_offer(parameters["offer"])
        candidate = parameters["candidate"]
        if parameters.get("cursor") is not None:
            raise ValueError("ranked scheduler_claim must not supply a legacy cursor.")
        offer = parameters["offer"]
        if candidate["lane"] != parameters["lane"] or candidate["admission_role"] != parameters["admission_role"]:
            raise ValueError("scheduler_claim role or lane differs from its observation.")
        if offer["lane"] != candidate["lane"] or offer["task_id"] != candidate["task_id"]:
            raise ValueError("scheduler_claim offer differs from its observation.")
        if (
            offer["attempt_id"] != candidate["attempt_id"]
            or offer["attempt_number"] != candidate["attempt_number"]
            or offer["fencing_token"] != candidate["fencing_token"]
            or len(offer["gpu_ids"]) != candidate["requested_gpus"]
            or offer["cpu_slots"] != candidate["requested_cpus"]
            or offer["group_name"] != candidate["group_name"]
            or offer["group_dispatch_epoch"] != candidate.get("group_dispatch_epoch")
            or offer["group_worker_set_epoch"] != candidate.get("group_worker_set_epoch")
            or offer["worker_state_epoch"] != candidate.get("worker_state_epoch")
            or offer["worker_scheduling_role"] != candidate.get("worker_scheduling_role")
            or offer["gpu_limit_gpus"] != candidate.get("gpu_limit_gpus")
        ):
            raise ValueError("scheduler_claim offer identity differs from its observation.")
    elif operation_kind == "scheduler_launch_authorize":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "claim_identity"}),
            "scheduler_launch_authorize parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["claim_identity"] = _validate_claim_identity(parameters["claim_identity"])
    elif operation_kind == "scheduler_reservation_reconcile":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "reservation_identity"}),
            "scheduler_reservation_reconcile parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["reservation_identity"] = _validate_reservation_identity(parameters["reservation_identity"])
    elif operation_kind == "maintenance_flush_event":
        _require_exact_keys(
            parameters,
            frozenset({"machine_name", "bucket", "filename", "event_id", "sha256"}),
            "maintenance_flush_event parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["bucket"] = _require_identifier(parameters["bucket"], "bucket")
        if parameters["bucket"] in {".", ".."}:
            raise ValueError("bucket must be one local event directory name.")
        event_id = _require_text(parameters["event_id"], "event_id", maximum=32)
        if not _EVENT_ID.fullmatch(event_id):
            raise ValueError("event_id must be a lowercase 16- or 32-character hexadecimal ID.")
        parameters["event_id"] = event_id
        filename = _require_text(parameters["filename"], "filename", maximum=37)
        if filename != f"{event_id}.json":
            raise ValueError("filename must be the exact JSON filename for event_id.")
        parameters["filename"] = filename
        digest = _require_text(parameters["sha256"], "sha256", maximum=64)
        if not _SHA256_DIGEST.fullmatch(digest):
            raise ValueError("sha256 must be a lowercase 64-character hexadecimal digest.")
        parameters["sha256"] = digest
    elif operation_kind == "machine_snapshot_publish":
        _require_exact_keys(
            parameters,
            frozenset(
                {
                    "machine_name",
                    "instance_id",
                    "pid",
                    "visible_gpu_ids",
                    "reserved_gpu_ids",
                    "reservation_summaries",
                    "heartbeat_interval_seconds",
                    "started_at",
                    "snapshot_at",
                    "gpu_policy",
                    "stop_reason",
                }
            ),
            "machine_snapshot_publish parameters",
        )
        parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
        parameters["instance_id"] = _require_identifier(parameters["instance_id"], "instance_id")
        pid = parameters["pid"]
        if pid is not None:
            parameters["pid"] = _require_nonnegative_int(pid, "pid", positive=True)
        for field in ("visible_gpu_ids", "reserved_gpu_ids"):
            gpu_ids = parameters[field]
            if (
                not isinstance(gpu_ids, list | tuple)
                or len(gpu_ids) > 4096
                or any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in gpu_ids)
                or len(set(gpu_ids)) != len(gpu_ids)
            ):
                raise ValueError(f"{field} is invalid.")
            parameters[field] = sorted(gpu_ids)
        summaries = parameters["reservation_summaries"]
        if not isinstance(summaries, list | tuple) or len(summaries) > 4096:
            raise ValueError("reservation_summaries is invalid.")
        parameters["reservation_summaries"] = [_validate_machine_reservation(item) for item in summaries]
        interval = parameters["heartbeat_interval_seconds"]
        if (
            type(interval) not in {int, float}
            or (type(interval) is float and not math.isfinite(interval))
            or interval <= 0
            or interval > 86_400
        ):
            raise ValueError("heartbeat_interval_seconds is invalid.")
        parameters["started_at"] = _require_timestamp(parameters["started_at"], "started_at")
        parameters["snapshot_at"] = _require_timestamp(parameters["snapshot_at"], "snapshot_at")
        policy = _bounded_json_value(parameters["gpu_policy"], "gpu_policy")
        if not isinstance(policy, dict):
            raise ValueError("gpu_policy must be an object.")
        parameters["gpu_policy"] = policy
        stop_reason = parameters["stop_reason"]
        if stop_reason is not None:
            stop_reason = _require_text(stop_reason, "stop_reason", maximum=64)
            if stop_reason not in {"idle", "stopped", "stopped_by_signal", "unhandled_exception"}:
                raise ValueError("stop_reason is invalid.")
        parameters["stop_reason"] = stop_reason
    else:
        raise ValueError("operation_kind is not supported by this protocol version.")
    return parameters
