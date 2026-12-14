"""Wire contracts for scheduler quiescence and capacity-scoped Idle Job probes."""

from typing import Any, Mapping

from .fields import _require_exact_keys, _require_identifier, _require_nonnegative_int, _require_text

_OPERATION_LABELS = {
    "scheduler_quiescence_probe": "scheduler quiescence probe",
    "idle_job_probe": "idle job probe",
}
OPERATIONS = frozenset(_OPERATION_LABELS)
_PROBE_FIELDS = frozenset({"machine_name", "probe_state"})
_IDLE_JOB_FIELDS = _PROBE_FIELDS | {"gpu_capacity", "cpu_capacity"}
OPTIONAL_CAPACITY_FIELDS = frozenset(
    {
        "visible_gpus",
        "draining_gpus",
        "external_busy_gpus",
        "reserved_gpus",
        "external_vram_policy",
        "capacity_known",
        "group_usage_known",
        "provisional_offer_deducted",
        "provisional_offer_gpus",
        "provisional_offer_task_id",
        "is_stale",
        "snapshot_generation",
    }
)


def validate_optional_capacity_params(parameters: dict[str, Any]) -> None:
    """Validate optional machine-wide capacity evidence fields when present."""
    for field in ("visible_gpus", "draining_gpus", "external_busy_gpus", "reserved_gpus"):
        if field in parameters and parameters[field] is not None:
            gpu_ids = parameters[field]
            if (
                not isinstance(gpu_ids, list | tuple)
                or len(gpu_ids) > 4096
                or any(type(gid) is not int or gid < 0 for gid in gpu_ids)
                or len(set(gpu_ids)) != len(gpu_ids)
            ):
                raise ValueError(f"{field} is invalid.")
            parameters[field] = sorted(gpu_ids)
    for field in ("capacity_known", "group_usage_known", "provisional_offer_deducted", "is_stale"):
        if field in parameters and type(parameters[field]) is not bool:
            raise ValueError(f"{field} must be a boolean.")
    if "provisional_offer_gpus" in parameters and parameters["provisional_offer_gpus"] is not None:
        if _require_nonnegative_int(parameters["provisional_offer_gpus"], "provisional_offer_gpus") > 4096:
            raise ValueError("provisional_offer_gpus exceeds its bound.")
    if "external_vram_policy" in parameters and parameters["external_vram_policy"] is not None:
        policy = _require_text(parameters["external_vram_policy"], "external_vram_policy", maximum=32)
        if policy not in {"ignore", "prefer-clean", "skip-busy"}:
            raise ValueError("external_vram_policy is invalid.")
        parameters["external_vram_policy"] = policy
    if "provisional_offer_task_id" in parameters and parameters["provisional_offer_task_id"] is not None:
        parameters["provisional_offer_task_id"] = _require_identifier(
            parameters["provisional_offer_task_id"], "provisional_offer_task_id"
        )
    if "snapshot_generation" in parameters and parameters["snapshot_generation"] is not None:
        gen = parameters["snapshot_generation"]
        if type(gen) is int:
            _require_nonnegative_int(gen, "snapshot_generation")
        else:
            parameters["snapshot_generation"] = _require_text(gen, "snapshot_generation", maximum=128)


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
    required = _IDLE_JOB_FIELDS if is_idle_job else _PROBE_FIELDS
    allowed = required | OPTIONAL_CAPACITY_FIELDS
    if not required.issubset(parameters) or not set(parameters).issubset(allowed):
        raise ValueError(f"{kind} parameters have missing or unknown fields.")
    parameters["machine_name"] = _require_identifier(parameters["machine_name"], "machine_name")
    parameters["probe_state"] = _probe_state(
        parameters["probe_state"], f"{_OPERATION_LABELS[kind]} cannot carry primary dependency rechecks."
    )
    if is_idle_job:
        for field in ("gpu_capacity", "cpu_capacity"):
            parameters[field] = _require_nonnegative_int(parameters[field], field)
    validate_optional_capacity_params(parameters)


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
