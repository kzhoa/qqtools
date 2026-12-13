"""Wire contracts for scheduler quiescence and capacity-scoped Idle Job probes."""

from typing import Any, Mapping

from ...primary_probe_transport import validate_probe_state
from .fields import _require_exact_keys, _require_identifier, _require_nonnegative_int

_OPERATION_LABELS = {
    "scheduler_quiescence_probe": "scheduler quiescence probe",
    "idle_job_probe": "idle job probe",
}
OPERATIONS = frozenset(_OPERATION_LABELS)
_PROBE_FIELDS = frozenset({"machine_name", "probe_state"})
_IDLE_JOB_FIELDS = _PROBE_FIELDS | {"gpu_capacity", "cpu_capacity"}


def _probe_state(value: object, recheck_error: str) -> dict[str, Any]:
    if isinstance(value, Mapping) and value.get("scheduling_model") == "ranked_queue_v1":
        _require_exact_keys(value, frozenset({"scheduling_model", "continuation"}), "ranked quiescence probe_state")
        return dict(value)
    state = validate_probe_state(value)
    if any(route["recheck"] is not None for route in state["routes"].values()):
        raise ValueError(recheck_error)
    return state


def validate_parameters(kind: str, parameters: dict[str, Any]) -> None:
    is_idle_job = kind == "idle_job_probe"
    _require_exact_keys(parameters, _IDLE_JOB_FIELDS if is_idle_job else _PROBE_FIELDS, f"{kind} parameters")
    parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    parameters["probe_state"] = _probe_state(
        parameters["probe_state"], f"{_OPERATION_LABELS[kind]} cannot carry primary dependency rechecks."
    )
    if is_idle_job:
        for field in ("gpu_capacity", "cpu_capacity"):
            parameters[field] = _require_nonnegative_int(parameters[field], field)


def validate_source(kind: str, revisions: Mapping[str, Any], offer_id: str | None) -> None:
    _require_exact_keys(revisions, frozenset(), f"{kind} source_revisions")
    if offer_id is not None:
        raise ValueError(f"{_OPERATION_LABELS[kind]} cannot name a provisional offer.")


def validate_evidence(evidence: dict[str, Any]) -> None:
    if evidence.get("scheduling_model") == "ranked_queue_v1":
        _require_exact_keys(
            evidence, frozenset({"state", "probe_state", "scheduling_model"}), "ranked scheduler quiescence evidence"
        )
        if evidence["state"] not in {"quiescent", "active", "pending"}:
            raise ValueError("scheduler quiescence state is invalid.")
        evidence["probe_state"] = _probe_state(
            evidence["probe_state"], "scheduler quiescence evidence cannot carry dependency rechecks."
        )
        return
    _require_exact_keys(evidence, frozenset({"state", "probe_state"}), "scheduler quiescence evidence")
    if evidence["state"] not in {"quiescent", "active", "pending"}:
        raise ValueError("scheduler quiescence state is invalid.")
    state = _probe_state(evidence["probe_state"], "scheduler quiescence evidence cannot carry dependency rechecks.")
    if evidence["state"] == "quiescent" and (
        state["pending_scopes"] or any(not route["is_complete"] for route in state["routes"].values())
    ):
        raise ValueError("scheduler quiescence requires both complete routes.")
    evidence["probe_state"] = state
