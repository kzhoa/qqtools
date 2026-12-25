"""Wire v3 validation, snapshot reader, and Push-over-Pull arbiter."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final, Literal

from ... import kernel as _k
from ... import storage as _s
from ...project.layout import ProjectLayout
from ...project.task_cell import TaskAggregate

_DEFAULT_TAIL_MAX_BYTES: Final[int] = 65_536
_DEFAULT_PULL_TIMEOUT_SECONDS: Final[float] = 0.30

PROTOCOL_VERSION_V3: Final[int] = 3
MAX_PAYLOAD_V3_BYTES: Final[int] = 8_192
MAX_SNAPSHOT_V3_BYTES: Final[int] = 16_384
MAX_METRICS: Final[int] = 32
_INT64_MIN: Final[int] = -(2**63)
_INT64_MAX: Final[int] = (1 << 63) - 1
_CODEC: Final[_s.StrictJsonCodec] = _s.StrictJsonCodec(max_depth=16)

_PAYLOAD_KEYS = frozenset({"protocol_version", "update_id", "activity", "overall", "metrics", "completeness"})
_OPT_PAYLOAD_KEYS = frozenset({"local_seq"})
_PROGRESS_SEQ_STRIDE: Final[int] = 1_000_000_000
_ACTIVITY_KEYS = frozenset({"stage", "current", "total", "unit", "message"})
_OVERALL_KEYS = frozenset({"current", "total", "unit", "label"})
_COMPLETENESS_KEYS = frozenset({"complete", "omitted_metrics", "reasons"})
_REASONS = frozenset({"invalid_metrics", "metric_limit", "size_limit"})
_SNAPSHOT_KEYS = frozenset(
    {
        "protocol_version",
        "schema_version",
        "task_id",
        "attempt_id",
        "attempt_number",
        "fencing_token",
        "registration_generation",
        "machine_name",
        "producer_context_id",
        "progress_seq",
        "source_update_id",
        "payload_digest",
        "reported_at",
        "advanced_at",
        "progress",
    }
)
_METRIC_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]{0,63}\Z", re.ASCII)
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}\Z", re.ASCII)
_GUARD_ERRORS = (_s.ReadOnlyViolationError, _s.IoBoundaryViolationError)
_LIVE_PULL_PHASES = frozenset({"starting", "running"})
PullCallable = Callable[[], dict[str, Any] | None]


def _req(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise _k.ValidationError(code, msg)


def _layout_of(value: ProjectLayout | Path) -> ProjectLayout:
    return value if isinstance(value, ProjectLayout) else ProjectLayout(value)


def progress_snapshot_path(layout: ProjectLayout, task_id: _k.TaskId, attempt_id: _k.AttemptId) -> Path:
    """Return ``progress-v3/<task_id>/<attempt_id>.json`` after verifying attempt ownership."""
    _req(type(task_id) is _k.TaskId and type(attempt_id) is _k.AttemptId, "invalid_progress_identity", "Bad IDs.")
    _req(attempt_id.task_id == task_id, "attempt_task_mismatch", f"{attempt_id.value!r} != {task_id.value!r}.")
    return layout.task_progress_dir(task_id) / f"{attempt_id.value}.json"


def _int64_nonneg(value: object) -> bool:
    return type(value) is int and 0 <= value <= _INT64_MAX


def _valid_text(value: object, max_bytes: int, *, optional: bool = False) -> bool:
    if optional and value is None:
        return True
    if type(value) is not str or (not optional and not value) or len(value) > max_bytes:
        return False
    try:
        if len(value.encode("utf-8", errors="strict")) > max_bytes:
            return False
    except UnicodeEncodeError:
        return False
    return all(ord(ch) >= 32 and ord(ch) != 127 for ch in value)


def _exact_dict(
    value: object,
    keys: frozenset[str],
    label: str,
    code: str = "invalid_progress_v3",
    opt: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    _req(type(value) is dict, code, f"{label} must be a JSON object.")
    try:
        _s.require_mapping_exact_keys(value, keys, optional=opt, record_type=label)
    except _s.StrictJsonError as exc:
        raise _k.ValidationError(code, str(exc)) from exc
    return value


def _validate_metrics(value: object) -> dict[str, int | float]:
    _req(type(value) is dict and len(value) <= MAX_METRICS, "invalid_progress_v3", "metrics must be dict (<= 32).")
    result: dict[str, int | float] = {}
    for name, metric in dict.items(value):
        _req(
            type(name) is str and len(name) <= 64 and _METRIC_NAME_RE.fullmatch(name) is not None,
            "invalid_progress_v3",
            f"Bad metric name: {name!r}.",
        )
        if type(metric) is int:
            _req(_INT64_MIN <= metric <= _INT64_MAX, "invalid_progress_v3", f"Metric {name!r} exceeds int64.")
        elif type(metric) is float:
            _req(math.isfinite(metric), "invalid_progress_v3", f"Metric {name!r} must be finite.")
        else:
            raise _k.ValidationError("invalid_progress_v3", f"Metric {name!r} must be int or float (not bool).")
        result[name] = metric
    return result


def _validate_completeness(value: object, metrics: Mapping[str, int | float]) -> dict[str, Any]:
    obj = _exact_dict(value, _COMPLETENESS_KEYS, "progress_v3.completeness")
    complete, omitted, reasons = obj["complete"], obj["omitted_metrics"], obj["reasons"]
    _req(type(complete) is bool, "invalid_progress_v3", "completeness.complete must be strict bool.")
    _req(omitted is None or _int64_nonneg(omitted), "invalid_progress_v3", "Bad completeness.omitted_metrics.")
    _req(type(reasons) is list and len(reasons) <= len(_REASONS), "invalid_progress_v3", "Bad completeness.reasons.")
    norm: list[str] = []
    for reason in reasons:
        _req(type(reason) is str and reason in _REASONS and reason not in norm, "invalid_progress_v3", "Bad reason.")
        norm.append(reason)
    _req(not (complete and (omitted != 0 or norm)), "invalid_progress_v3", "Inconsistent complete metrics.")
    _req(not (not complete and (not norm or omitted == 0)), "invalid_progress_v3", "Inconsistent incomplete metrics.")
    _req(omitted is not None or (norm == ["invalid_metrics"] and not metrics), "invalid_progress_v3", "Bad null omit.")
    _req(not ({"metric_limit", "size_limit"}.intersection(norm) and not omitted), "invalid_progress_v3", "Need omit>0.")
    return {"complete": complete, "omitted_metrics": omitted, "reasons": norm}


def validate_payload_v3(value: Any) -> dict[str, Any]:
    """Strictly validate one wire v3 progress payload (``<= 8 KiB`` canonical UTF-8)."""
    obj = _exact_dict(value, _PAYLOAD_KEYS, "progress_v3.payload", opt=_OPT_PAYLOAD_KEYS)
    _req(type(obj["protocol_version"]) is int and obj["protocol_version"] == 3, "invalid_progress_v3", "Need v3.")
    uid = obj["update_id"]
    _req(
        type(uid) is str and uid not in {".", ".."} and _IDENTIFIER_RE.fullmatch(uid) is not None,
        "invalid_progress_v3",
        f"Bad update_id: {uid!r}.",
    )
    act = _exact_dict(obj["activity"], _ACTIVITY_KEYS, "progress_v3.activity")
    text_ok = (
        _valid_text(act["stage"], 64)
        and _valid_text(act["unit"], 32, optional=True)
        and _valid_text(act["message"], 1024, optional=True)
    )
    _req(text_ok, "invalid_progress_v3", "Invalid activity text.")
    cur, tot = act["current"], act["total"]
    _req(
        (cur is None or _int64_nonneg(cur)) and (tot is None or _int64_nonneg(tot)),
        "invalid_progress_v3",
        "Bad counter.",
    )
    _req(cur is None or tot is None or cur <= tot, "invalid_progress_v3", "activity current exceeds total.")
    overall: dict[str, Any] | None = None
    if obj["overall"] is not None:
        ov = _exact_dict(obj["overall"], _OVERALL_KEYS, "progress_v3.overall")
        ocur, otot = ov["current"], ov["total"]
        _req(
            _int64_nonneg(ocur) and (otot is None or (_int64_nonneg(otot) and ocur <= otot)),
            "invalid_progress_v3",
            "Invalid overall counter.",
        )
        _req(
            _valid_text(ov["unit"], 32) and _valid_text(ov["label"], 64, optional=True) and ov["label"] != "",
            "invalid_progress_v3",
            "Invalid overall text.",
        )
        overall = {"current": ocur, "total": otot, "unit": ov["unit"], "label": ov["label"]}
    metrics = _validate_metrics(obj["metrics"])
    result = {
        "protocol_version": PROTOCOL_VERSION_V3,
        "update_id": uid,
        "activity": {
            "stage": act["stage"],
            "current": cur,
            "total": tot,
            "unit": act["unit"],
            "message": act["message"],
        },
        "overall": overall,
        "metrics": metrics,
        "completeness": _validate_completeness(obj["completeness"], metrics),
    }
    if "local_seq" in obj:
        seq = obj["local_seq"]
        _req(type(seq) is int and 0 <= seq < _PROGRESS_SEQ_STRIDE, "invalid_progress_v3", "Bad local_seq.")
        result["local_seq"] = seq
    try:
        _CODEC.encode_canonical_bytes(result, max_bytes=MAX_PAYLOAD_V3_BYTES, record_type="progress_v3.payload")
    except (_s.RecordSizeError, _s.StrictJsonError) as exc:
        raise _k.ValidationError("invalid_progress_v3", str(exc)) from exc
    return result


def semantic_key_v3(payload: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return a canonical full-content key for v3 payload deduplication."""
    act, overall, comp = payload["activity"], payload["overall"], payload["completeness"]
    return (
        tuple(act[k] for k in ("stage", "current", "total", "unit", "message")),
        None if overall is None else tuple(overall[k] for k in ("current", "total", "unit", "label")),
        tuple(sorted(payload["metrics"].items())),
        (comp["complete"], comp["omitted_metrics"], tuple(comp["reasons"])),
    )


def advancement_key_v3(payload: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return a progress-only key for ``advanced_at`` (excludes message, label, metrics, completeness)."""
    act, overall = payload["activity"], payload["overall"]
    return (
        tuple(act[k] for k in ("stage", "current", "total", "unit")),
        None if overall is None else tuple(overall[k] for k in ("current", "total", "unit")),
    )


def validate_snapshot_v3(value: Any) -> dict[str, Any]:
    """Strictly validate one persisted ``progress-v3/<task_id>/<attempt_id>.json`` snapshot."""
    obj = _exact_dict(value, _SNAPSHOT_KEYS, "progress_v3.snapshot", code="invalid_progress_snapshot")
    for field in ("protocol_version", "schema_version"):
        _req(type(obj[field]) is int and obj[field] == 3, "invalid_progress_snapshot", f"Bad {field}.")
    tid, aid = _k.TaskId(obj["task_id"]), _k.AttemptId.parse(obj["attempt_id"])
    _req(
        aid.task_id == tid and type(obj["attempt_number"]) is int and obj["attempt_number"] == aid.attempt_number,
        "invalid_progress_snapshot",
        "Snapshot task/attempt identity mismatch.",
    )
    _k.FencingToken(obj["fencing_token"])
    _k.Incarnation(obj["registration_generation"])
    _k.MachineName(obj["machine_name"])
    _k.require_bounded_utf8(obj["producer_context_id"], "producer_context_id", max_bytes=128, allow_empty=False)
    _req(_int64_nonneg(obj["progress_seq"]), "invalid_progress_snapshot", "Invalid progress_seq.")
    ts_ok = _k.is_valid_utc_timestamp(obj["reported_at"]) and _k.is_valid_utc_timestamp(obj["advanced_at"])
    _req(ts_ok, "invalid_progress_snapshot", "Invalid snapshot UTC timestamp.")
    progress = validate_payload_v3(obj["progress"])
    _req(obj["source_update_id"] == progress["update_id"], "invalid_progress_snapshot", "source_update_id mismatch.")
    digest_ok = _k.Digest(obj["payload_digest"]) == _k.Digest(_CODEC.digest(progress))
    _req(digest_ok, "invalid_progress_snapshot", "payload_digest mismatch.")
    try:
        _CODEC.encode_canonical_bytes(obj, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    except (_s.RecordSizeError, _s.StrictJsonError) as exc:
        raise _k.ValidationError("invalid_progress_snapshot", str(exc)) from exc
    return {**obj, "progress": progress}


def _status_obs(state: str, reason: str, task_id: str | None = None, attempt_id: str | None = None) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "status": "unavailable",
        "observation_state": state,
        "reason": reason,
        "source": "push",
        "protocol_version": PROTOCOL_VERSION_V3,
    }
    if task_id is not None:
        obs["task_id"] = task_id
    if attempt_id is not None:
        obs["attempt_id"] = attempt_id
    return obs


def read_push_v3_snapshot(
    layout: ProjectLayout | Path,
    *,
    task_id: _k.TaskId,
    attempt_id: _k.AttemptId,
    fencing_token: _k.FencingToken,
    registration_generation: _k.Incarnation,
    machine_name: _k.MachineName | None = None,
    cleanup_pending: bool = False,
    store: _s.DurableStore | None = None,
) -> dict[str, Any]:
    """Read and identity-verify one shared ``progress-v3/<task_id>/<attempt_id>.json`` snapshot."""
    if cleanup_pending:
        return _status_obs("unavailable", "cleanup", task_id.value, attempt_id.value)
    snap_path = progress_snapshot_path(_layout_of(layout), task_id, attempt_id)
    durable = _s.DurableStore(codec=_CODEC) if store is None else store
    try:
        raw = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    except _GUARD_ERRORS:
        raise
    except FileNotFoundError:
        return _status_obs("no_report", "no_snapshot", task_id.value, attempt_id.value)
    except (_s.RecordSizeError, _s.StrictJsonError):
        return _status_obs("unavailable", "invalid_snapshot", task_id.value, attempt_id.value)
    except (OSError, _s.SymlinkRejectedError, _s.InvalidFileTypeError):
        return _status_obs("unavailable", "read_failed", task_id.value, attempt_id.value)
    try:
        snap = validate_snapshot_v3(raw)
    except _k.ValidationError:
        return _status_obs("unavailable", "invalid_snapshot", task_id.value, attempt_id.value)
    identity_ok = (
        snap["task_id"] == task_id.value
        and snap["attempt_id"] == attempt_id.value
        and snap["attempt_number"] == attempt_id.attempt_number
        and snap["fencing_token"] == fencing_token.value
        and snap["registration_generation"] == registration_generation.value
        and (machine_name is None or snap["machine_name"] == machine_name.value)
    )
    if not identity_ok:
        return _status_obs("unavailable", "identity_mismatch", task_id.value, attempt_id.value)
    return {
        **{k: v for k, v in snap.items() if k not in {"schema_version", "payload_digest"}},
        "status": "available",
        "observation_state": "available",
        "reason": None,
        "source": "push",
        "protocol_version": PROTOCOL_VERSION_V3,
    }


def arbitrate_progress(
    push_observation: Mapping[str, Any],
    *,
    task_phase: str,
    attempt_phase: str | None,
    pull_fn: PullCallable | None = None,
) -> dict[str, Any]:
    """Arbitrate strictly ``Accepted Push v3 > On-Demand Pull > No report yet`` without masking errors."""
    if push_observation.get("status") == "available" or push_observation.get("observation_state") == "unavailable":
        return dict(push_observation)
    can_pull = (
        pull_fn is not None
        and task_phase == "running"
        and attempt_phase in _LIVE_PULL_PHASES
        and push_observation.get("observation_state") == "no_report"
    )
    if not can_pull:
        return dict(push_observation)
    pulled = pull_fn()
    if (
        isinstance(pulled, Mapping)
        and pulled.get("status") == "available"
        and pulled.get("task_id") == push_observation.get("task_id")
        and pulled.get("attempt_id") == push_observation.get("attempt_id")
    ):
        return dict(pulled)
    return dict(push_observation)


def _check_running_registration(
    layout: ProjectLayout,
    *,
    machine_name: _k.MachineName,
    registration_generation: _k.Incarnation,
    store: _s.DurableStore | None = None,
) -> Literal["valid", "superseded", "unreadable"]:
    from ...project import ProjectTruthReader

    eff_store = store if store is not None else _s.DurableStore()
    try:
        reg = ProjectTruthReader(layout, storage=eff_store).read_machine_registration(
            machine_name, ensure_durable=False
        )
    except _GUARD_ERRORS:
        raise
    except (
        OSError,
        _s.StrictJsonError,
        _s.RecordSizeError,
        _s.SymlinkRejectedError,
        _s.InvalidFileTypeError,
        _k.ValidationError,
        _k.FailClosedError,
    ):
        return "unreadable"
    if reg is None:
        return "unreadable"
    if reg.status == "eligible" and reg.registration_generation == registration_generation:
        return "valid"
    return "superseded"


def observe_attempt_progress(
    layout: ProjectLayout | Path,
    *,
    task_id: _k.TaskId,
    attempt_id: _k.AttemptId,
    fencing_token: _k.FencingToken,
    registration_generation: _k.Incarnation,
    machine_name: _k.MachineName,
    task_phase: str,
    attempt_phase: str | None,
    cleanup_pending: bool = False,
    store: _s.DurableStore | None = None,
    enable_pull: bool = True,
    pull_fn: PullCallable | None = None,
    max_pull_bytes: int = _DEFAULT_TAIL_MAX_BYTES,
    pull_timeout_seconds: float = _DEFAULT_PULL_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Read Push v3 and optionally fall back to bounded Pull for a single attempt."""
    resolved = _layout_of(layout)
    if cleanup_pending:
        return _status_obs("unavailable", "cleanup", task_id.value, attempt_id.value)
    if task_phase == "queued" or (task_phase == "running" and attempt_phase == "claimed"):
        return _status_obs("pending", "not_started", task_id.value, attempt_id.value)
    reg_state = (
        _check_running_registration(
            resolved,
            machine_name=machine_name,
            registration_generation=registration_generation,
            store=store,
        )
        if task_phase == "running"
        else "valid"
    )
    if reg_state == "superseded":
        push_obs = _status_obs("no_report", "registration_superseded", task_id.value, attempt_id.value)
    elif reg_state == "unreadable":
        push_obs = _status_obs("unavailable", "registration_unreadable", task_id.value, attempt_id.value)
    else:
        push_obs = read_push_v3_snapshot(
            resolved,
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=fencing_token,
            registration_generation=registration_generation,
            machine_name=machine_name,
            cleanup_pending=cleanup_pending,
            store=store,
        )
    effective_pull: PullCallable | None = None
    if enable_pull:
        if pull_fn is not None:
            effective_pull = pull_fn
        else:

            def _default_pull() -> dict[str, Any] | None:
                from .pull_log import pull_progress_from_attempt_log

                return pull_progress_from_attempt_log(
                    resolved,
                    task_id.value,
                    attempt_id.value,
                    attempt_number=attempt_id.attempt_number,
                    machine_name=machine_name.value,
                    max_bytes=max_pull_bytes,
                    timeout_seconds=pull_timeout_seconds,
                )

            effective_pull = _default_pull
    return arbitrate_progress(push_obs, task_phase=task_phase, attempt_phase=attempt_phase, pull_fn=effective_pull)


def observe_task_progress(
    layout: ProjectLayout | Path,
    task: TaskAggregate,
    *,
    store: _s.DurableStore | None = None,
    enable_pull: bool = True,
    pull_fn: PullCallable | None = None,
    max_pull_bytes: int = _DEFAULT_TAIL_MAX_BYTES,
    pull_timeout_seconds: float = _DEFAULT_PULL_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Observe current-attempt wire v3 progress for ``task`` without previous-attempt fallback."""
    if task.control.cleanup_pending:
        return _status_obs(
            "unavailable",
            "cleanup",
            task.task_id.value,
            None if task.current_attempt is None else task.current_attempt.attempt_id.value,
        )
    if task.phase == "queued":
        return _status_obs("pending", "not_started", task.task_id.value)
    if task.active_claim is None or task.current_attempt is None:
        return _status_obs("no_report", "no_snapshot", task.task_id.value)
    return observe_attempt_progress(
        layout,
        task_id=task.task_id,
        attempt_id=task.current_attempt.attempt_id,
        fencing_token=task.active_claim.fencing_token,
        registration_generation=task.active_claim.registration_generation,
        machine_name=task.active_claim.machine_name,
        task_phase=task.phase,
        attempt_phase=task.current_attempt.phase,
        cleanup_pending=task.control.cleanup_pending,
        store=store,
        enable_pull=enable_pull,
        pull_fn=pull_fn,
        max_pull_bytes=max_pull_bytes,
        pull_timeout_seconds=pull_timeout_seconds,
    )


__all__ = (
    "MAX_METRICS",
    "MAX_PAYLOAD_V3_BYTES",
    "MAX_SNAPSHOT_V3_BYTES",
    "PROTOCOL_VERSION_V3",
    "PullCallable",
    "advancement_key_v3",
    "arbitrate_progress",
    "observe_attempt_progress",
    "observe_task_progress",
    "progress_snapshot_path",
    "read_push_v3_snapshot",
    "semantic_key_v3",
    "validate_payload_v3",
    "validate_snapshot_v3",
)
