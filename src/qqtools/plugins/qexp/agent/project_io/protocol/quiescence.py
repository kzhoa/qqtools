"""Wire contracts for scheduler quiescence and capacity-scoped Idle Job probes."""

from typing import Any, Mapping

from .fields import _require_exact_keys, _require_identifier, _require_nonnegative_int

_OPERATION_LABELS = {
    "scheduler_quiescence_probe": "scheduler quiescence probe",
    "idle_job_probe": "idle job probe",
}
OPERATIONS = frozenset(_OPERATION_LABELS)
_PROBE_FIELDS = frozenset({"machine_name", "probe_state"})
_IDLE_JOB_FIELDS = _PROBE_FIELDS | {"gpu_capacity", "cpu_capacity"}


def _copy_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_copy_json(item) for item in value]
    return value


# QQTOOLS-COMPAT-0037: Bounded L1 v1.4.6-controller / v1.5.0-worker shim for initial empty legacy probe_state.
def is_initial_empty_legacy_probe_state(value: object) -> bool:
    """Return True iff *value* is an untouched initial legacy PrimaryProbeSession payload."""
    if not isinstance(value, Mapping) or "scheduling_model" in value:
        return False
    routes = value.get("routes")
    if not isinstance(routes, Mapping) or not routes or not set(routes).issubset({"shared", "home"}):
        return False
    if value.get("next_recheck_scope") is not None:
        return False
    pending = value.get("pending_scopes")
    if pending is not None and (
        not isinstance(pending, list | tuple)
        or len(pending) > 2
        or any(not isinstance(scope, str) or scope not in {"shared", "home"} for scope in pending)
        or len(set(pending)) != len(pending)
    ):
        return False
    for route in routes.values():
        if not isinstance(route, Mapping):
            return False
        if route.get("is_complete") is not False:
            return False
        if route.get("revision") not in (None, 0):
            return False
        if route.get("cursor") is not None:
            return False
        if route.get("recheck") is not None:
            return False
    return True


def _probe_state(value: object, recheck_error: str) -> dict[str, Any]:
    if isinstance(value, Mapping) and value.get("scheduling_model") == "ranked_queue_v1":
        _require_exact_keys(value, frozenset({"scheduling_model", "continuation"}), "ranked quiescence probe_state")
        return _copy_json(value)
    # QQTOOLS-COMPAT-0037: Accept initial empty legacy probe_state on slice 1 from v1.4.6 controller.
    if is_initial_empty_legacy_probe_state(value):
        return _copy_json(value)
    if isinstance(value, Mapping) and isinstance(value.get("routes"), Mapping):
        routes = value["routes"]
        if any(isinstance(r, Mapping) and r.get("recheck") is not None for r in routes.values()):
            raise ValueError(recheck_error)
    raise ValueError("quiescence probe_state must use ranked_queue_v1.")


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
    if evidence.get("scheduling_model") != "ranked_queue_v1":
        raise ValueError("scheduler quiescence evidence must declare scheduling_model='ranked_queue_v1'.")
    _require_exact_keys(
        evidence, frozenset({"state", "probe_state", "scheduling_model"}), "ranked scheduler quiescence evidence"
    )
    if evidence["state"] not in {"quiescent", "active", "pending"}:
        raise ValueError("scheduler quiescence state is invalid.")
    probe_state = evidence["probe_state"]
    if not isinstance(probe_state, Mapping) or probe_state.get("scheduling_model") != "ranked_queue_v1":
        raise ValueError("scheduler quiescence evidence probe_state must use ranked_queue_v1.")
    evidence["probe_state"] = _probe_state(
        probe_state, "scheduler quiescence evidence cannot carry dependency rechecks."
    )
