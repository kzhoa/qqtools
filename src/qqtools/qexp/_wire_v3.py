"""Pure-stdlib wire v3 constants, validation, and O_NOFOLLOW advisory I/O."""

from __future__ import annotations

import errno
import json
import math
import os
import re
import stat
import uuid
import warnings
from collections.abc import Callable
from itertools import islice
from pathlib import Path
from typing import Any

PROTOCOL_VERSION_V3 = 3
MAX_PAYLOAD_V3_BYTES = 8192
MAX_SNAPSHOT_V3_BYTES = 16384
MAX_METRICS = 32
MAX_STAGE_BYTES = 64
MAX_UNIT_BYTES = 32
MAX_MESSAGE_BYTES = 1024
MAX_LABEL_BYTES = 64
PROGRESS_SEQ_STRIDE = 1_000_000_000

_MAX_NAME = 64
_I64_MIN, _I64_MAX = -(2**63), 2**63 - 1
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:/-]{0,63}\Z")
_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")
_REQ_KEYS = frozenset(("protocol_version", "update_id", "activity", "overall", "metrics", "completeness"))
_OPT_KEYS = frozenset(("local_seq",))
_ACT_KEYS = frozenset(("stage", "current", "total", "unit", "message"))
_OVR_KEYS = frozenset(("current", "total", "unit", "label"))
_CMP_KEYS = frozenset(("complete", "omitted_metrics", "reasons"))
_REASONS = frozenset(("invalid_metrics", "metric_limit", "size_limit"))
_INT_DTYPES = frozenset(("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"))
_warned_non_cpu = False


def valid_int64_nonnegative(value: object, *, optional: bool = False) -> bool:
    return (optional and value is None) or (type(value) is int and 0 <= value <= _I64_MAX)


def valid_text(value: object, limit: int, *, optional: bool = False) -> bool:
    if optional and value is None:
        return True
    if type(value) is not str or (not optional and not value) or len(value) > limit:
        return False
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return len(encoded) <= limit and all(
        (code := ord(c)) >= 32 and code != 127 and not (0x80 <= code <= 0x9F) for c in value
    )


def _exact_keys(value: dict[str, Any], required: frozenset[str], optional: frozenset[str] = frozenset()) -> bool:
    allowed = required | optional
    keys = {k for k in dict.__iter__(value) if type(k) is str and k in allowed}
    return len(keys) == dict.__len__(value) and required.issubset(keys)


def encode_json_v3(value: dict[str, Any], *, max_bytes: int = MAX_PAYLOAD_V3_BYTES) -> bytes:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > max_bytes:
        raise ValueError("progress record exceeds byte limit")
    return raw


def _coerce_item(item_fn: Any, *, is_float: bool) -> int | float | None:
    if not callable(item_fn):
        return None
    try:
        val = float(item_fn()) if is_float else int(item_fn())
    except Exception:
        return None
    return (val if math.isfinite(val) else None) if is_float else (val if _I64_MIN <= val <= _I64_MAX else None)


def coerce_scalar_metric(metric: object) -> int | float | None:
    """Coerce built-in, 0-D NumPy, and 0-D CPU PyTorch scalars via duck typing."""
    global _warned_non_cpu
    if type(metric) is int:
        return metric if _I64_MIN <= metric <= _I64_MAX else None
    if type(metric) is float:
        return metric if math.isfinite(metric) else None
    mod_root = type(metric).__module__.split(".", 1)[0]
    if mod_root == "numpy" and type(metric).__name__ != "bool_" and getattr(metric, "ndim", None) in (None, 0):
        kind = getattr(getattr(metric, "dtype", None), "kind", None)
        if kind in {"i", "u", "f"}:
            return _coerce_item(getattr(metric, "item", None), is_float=(kind == "f"))
    elif mod_root == "torch" and getattr(metric, "ndim", None) == 0:
        if getattr(getattr(metric, "device", None), "type", None) != "cpu":
            if not _warned_non_cpu:
                _warned_non_cpu = True
                warnings.warn("qexp progress ignores non-CPU PyTorch tensors.", RuntimeWarning, stacklevel=4)
            return None
        dtype = getattr(metric, "dtype", None)
        dname = str(dtype).rsplit(".", 1)[-1] if dtype is not None else ""
        is_cplx = getattr(metric, "is_complex", None)
        if dname == "bool" or (callable(is_cplx) and is_cplx()):
            return None
        is_flt = getattr(metric, "is_floating_point", None)
        if callable(is_flt) and is_flt():
            return _coerce_item(getattr(metric, "item", None), is_float=True)
        if dname in _INT_DTYPES:
            return _coerce_item(getattr(metric, "item", None), is_float=False)
    return None


def capture_metrics(
    metrics: object,
    *,
    source_count: int | None = None,
) -> tuple[dict[str, int | float], dict[str, Any]]:
    """Copy up to ``MAX_METRICS`` scalar entries and describe omissions."""
    if metrics is None:
        return {}, {"complete": True, "omitted_metrics": 0, "reasons": []}
    if type(metrics) is not dict:
        return {}, {"complete": False, "omitted_metrics": None, "reasons": ["invalid_metrics"]}
    initial, out, invalid = dict.__len__(metrics), {}, False
    for name, raw in islice(dict.items(metrics), MAX_METRICS):
        ok_name = type(name) is str and len(name) <= _MAX_NAME and _NAME_RE.fullmatch(name) is not None
        coerced = coerce_scalar_metric(raw) if ok_name else None
        if coerced is None:
            invalid = True
        else:
            out[name] = coerced
    if dict.__len__(metrics) != initial:
        raise RuntimeError("metrics dict changed size during capture")
    total_source = max(initial, source_count) if (type(source_count) is int and source_count >= initial) else initial
    omitted = total_source - len(out)
    reasons = [r for r, flag in (("invalid_metrics", invalid), ("metric_limit", total_source > MAX_METRICS)) if flag]
    return out, {"complete": omitted == 0, "omitted_metrics": omitted, "reasons": reasons}


def _check_counts(current: object, total: object, *, current_optional: bool) -> bool:
    if not valid_int64_nonnegative(current, optional=current_optional):
        return False
    if not valid_int64_nonnegative(total, optional=True):
        return False
    return current is None or total is None or current <= total  # type: ignore[operator]


def _validate_completeness(value: object, metrics: dict[str, int | float]) -> dict[str, Any]:
    if type(value) is not dict or not _exact_keys(value, _CMP_KEYS):
        raise ValueError("invalid progress completeness")
    complete, omitted, reasons = value["complete"], value["omitted_metrics"], value["reasons"]
    if type(complete) is not bool or (omitted is not None and not valid_int64_nonnegative(omitted)):
        raise ValueError("invalid progress completeness")
    if type(reasons) is not list or len(reasons) > len(_REASONS):
        raise ValueError("invalid progress completeness reasons")
    norm: list[str] = []
    for r in reasons:
        if type(r) is not str or r not in _REASONS or r in norm:
            raise ValueError("invalid progress completeness reason")
        norm.append(r)
    if (complete and (omitted != 0 or norm)) or (not complete and (not norm or omitted == 0)):
        raise ValueError("inconsistent progress completeness")
    if omitted is None and (norm != ["invalid_metrics"] or metrics):
        raise ValueError("unknown omitted count requires invalid_metrics")
    if any(r in norm for r in ("metric_limit", "size_limit")) and not omitted:
        raise ValueError("truncated metrics require positive omitted count")
    return {"complete": complete, "omitted_metrics": omitted, "reasons": norm}


def validate_payload_v3(value: Any) -> dict[str, Any]:
    """Validate and normalize one complete progress-v3 payload (<= 8 KiB)."""
    if type(value) is not dict or not _exact_keys(value, _REQ_KEYS, _OPT_KEYS):
        raise ValueError("invalid progress-v3 fields")
    if type(value["protocol_version"]) is not int or value["protocol_version"] != PROTOCOL_VERSION_V3:
        raise ValueError("unsupported progress protocol")
    uid = value["update_id"]
    if type(uid) is not str or uid in {".", ".."} or not _ID_RE.fullmatch(uid):
        raise ValueError("invalid progress identity")
    act, ovr, raw_m = value["activity"], value["overall"], value["metrics"]
    if (
        type(act) is not dict
        or not _exact_keys(act, _ACT_KEYS)
        or not valid_text(act["stage"], MAX_STAGE_BYTES)
        or not valid_text(act["unit"], MAX_UNIT_BYTES, optional=True)
        or not valid_text(act["message"], MAX_MESSAGE_BYTES, optional=True)
        or not _check_counts(act["current"], act["total"], current_optional=True)
    ):
        raise ValueError("invalid progress-v3 activity")
    if ovr is not None and (
        type(ovr) is not dict
        or not _exact_keys(ovr, _OVR_KEYS)
        or not _check_counts(ovr["current"], ovr["total"], current_optional=False)
        or not valid_text(ovr["unit"], MAX_UNIT_BYTES)
        or not valid_text(ovr["label"], MAX_LABEL_BYTES, optional=True)
        or ovr["label"] == ""
    ):
        raise ValueError("invalid progress-v3 overall")
    if type(raw_m) is not dict or len(raw_m) > MAX_METRICS:
        raise ValueError("invalid progress metrics")
    metrics: dict[str, int | float] = {}
    for k, v in dict.items(raw_m):
        ok_k = type(k) is str and len(k) <= _MAX_NAME and _NAME_RE.fullmatch(k) is not None
        ok_v = (type(v) is int and _I64_MIN <= v <= _I64_MAX) or (type(v) is float and math.isfinite(v))
        if not ok_k or not ok_v:
            raise ValueError("invalid progress metric entry")
        metrics[k] = v
    result: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION_V3,
        "update_id": uid,
        "activity": {k: act[k] for k in ("stage", "current", "total", "unit", "message")},
        "overall": None if ovr is None else {k: ovr[k] for k in ("current", "total", "unit", "label")},
        "metrics": metrics,
        "completeness": _validate_completeness(value["completeness"], metrics),
    }
    if "local_seq" in value:
        seq = value["local_seq"]
        if type(seq) is not int or not 0 <= seq < PROGRESS_SEQ_STRIDE:
            raise ValueError("invalid progress local_seq")
        result["local_seq"] = seq
    encode_json_v3(result, max_bytes=MAX_PAYLOAD_V3_BYTES)
    return result


def fit_payload_v3(
    *,
    update_id: str,
    stage: str,
    current: int | None,
    total: int | None,
    unit: str | None,
    message: str | None,
    overall: dict[str, Any] | None,
    metrics: dict[str, int | float],
    completeness: dict[str, Any],
    local_seq: int | None = None,
) -> dict[str, Any] | None:
    """Trim trailing metrics to fit 8 KiB; return None if base cannot fit."""
    retained, omitted, reasons = dict(metrics), completeness["omitted_metrics"], list(completeness["reasons"])
    while True:
        payload: dict[str, Any] = {
            "protocol_version": PROTOCOL_VERSION_V3,
            "update_id": update_id,
            "activity": {"stage": stage, "current": current, "total": total, "unit": unit, "message": message},
            "overall": overall,
            "metrics": retained,
            "completeness": {
                "complete": completeness["complete"] and omitted == 0,
                "omitted_metrics": omitted,
                "reasons": reasons,
            },
        }
        if local_seq is not None:
            payload["local_seq"] = local_seq
        try:
            return validate_payload_v3(payload)
        except ValueError as exc:
            if "byte limit" not in str(exc):
                raise
        if not retained:
            return None
        retained.popitem()
        omitted = 1 if omitted is None else omitted + 1
        if "size_limit" not in reasons:
            reasons.append("size_limit")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate progress field")
        out[k] = v
    return out


def read_advisory_snapshot(path: Path, *, max_bytes: int = MAX_SNAPSHOT_V3_BYTES) -> dict[str, Any]:
    """Bounded O_NOFOLLOW read; rejects symlinks, FIFOs, devices, and oversized files."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise ValueError("invalid progress file")
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("progress record exceeds byte limit")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(obj, dict):
        raise ValueError("progress record must be an object")
    return obj


def read_payload_v3(path: Path) -> dict[str, Any]:
    return validate_payload_v3(read_advisory_snapshot(path, max_bytes=MAX_PAYLOAD_V3_BYTES))


def _check_regular(name: str, dir_fd: int) -> None:
    try:
        info = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("invalid progress target")


def replace_advisory_snapshot(
    path: Path,
    value: dict[str, Any],
    *,
    max_bytes: int = MAX_SNAPSHOT_V3_BYTES,
    before_replace: Callable[[], None] | None = None,
) -> None:
    """Atomic dir_fd + O_NOFOLLOW advisory replace; no fsync and no mkdir."""
    raw = encode_json_v3(value, max_bytes=max_bytes)
    dflags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    tflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    dir_fd, tmp_name = os.open(path.parent, dflags), None
    try:
        _check_regular(path.name, dir_fd)
        for _ in range(4):
            cand = f".{path.name}.{uuid.uuid4().hex[:12]}.tmp"
            try:
                fd, tmp_name = os.open(cand, tflags, 0o600, dir_fd=dir_fd), cand
                break
            except OSError as exc:
                if exc.errno != errno.EEXIST:
                    raise
        if tmp_name is None:
            raise OSError(errno.EEXIST, "unable to allocate progress temp file")
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        if before_replace is not None:
            before_replace()
        _check_regular(path.name, dir_fd)
        os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None
    finally:
        try:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    pass
        finally:
            os.close(dir_fd)


def semantic_key_v3(payload: dict[str, Any]) -> tuple[Any, ...]:
    """Return a content-only v3 key ignoring ``update_id`` and ``local_seq``."""
    body = payload["progress"] if type(payload.get("progress")) is dict else payload
    act, ovr, m, cmp = (
        body.get("activity", {}),
        body.get("overall"),
        body.get("metrics", {}),
        body.get("completeness", {}),
    )
    return (
        tuple(act.get(k) for k in ("stage", "current", "total", "unit", "message")),
        tuple(ovr.get(k) for k in ("current", "total", "unit", "label")) if type(ovr) is dict else None,
        tuple(sorted(m.items())) if type(m) is dict else None,
        (cmp.get("complete"), cmp.get("omitted_metrics"), tuple(cmp.get("reasons", ()))),
    )


def advancement_key_v3(payload: dict[str, Any]) -> tuple[Any, ...]:
    """Return a progress-only v3 key covering ``activity.{stage,current,total,unit}`` and ``overall.{current,total,unit}``."""
    body = payload["progress"] if type(payload.get("progress")) is dict else payload
    act, ovr = body.get("activity", {}), body.get("overall")
    return (
        tuple(act.get(k) for k in ("stage", "current", "total", "unit")),
        tuple(ovr.get(k) for k in ("current", "total", "unit")) if type(ovr) is dict else None,
    )


__all__ = (
    "MAX_LABEL_BYTES",
    "MAX_MESSAGE_BYTES",
    "MAX_METRICS",
    "MAX_PAYLOAD_V3_BYTES",
    "MAX_SNAPSHOT_V3_BYTES",
    "MAX_STAGE_BYTES",
    "MAX_UNIT_BYTES",
    "PROGRESS_SEQ_STRIDE",
    "PROTOCOL_VERSION_V3",
    "advancement_key_v3",
    "capture_metrics",
    "coerce_scalar_metric",
    "encode_json_v3",
    "fit_payload_v3",
    "read_advisory_snapshot",
    "read_payload_v3",
    "replace_advisory_snapshot",
    "semantic_key_v3",
    "valid_int64_nonnegative",
    "valid_text",
    "validate_payload_v3",
)
