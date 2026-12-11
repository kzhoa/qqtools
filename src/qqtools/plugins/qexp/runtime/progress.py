"""Attempt-bound application observations, isolated from execution authority.

The passive runner provisions only machine-local channel identity. The agent's
isolated progress transaction is the sole agent shared progress writer. Nothing in this
module renews an Attempt lease, changes Task/Attempt truth, sends a signal, or
releases a resource.
"""

from __future__ import annotations

import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qqtools.qexp._progress_protocol import (
    identifier,
    read_advisory_snapshot,
    replace_advisory_snapshot,
    validate_payload,
)

from .locks import exclusive

_IDENTITY = (
    "task_id",
    "attempt_id",
    "attempt_number",
    "machine_name",
    "launch_id",
    "wrapper_pid",
    "wrapper_start_time_ticks",
)
_TERMINAL = frozenset(("succeeded", "failed", "cancelled"))


def _valid_interval(value: Any) -> int | float:
    if type(value) not in (int, float) or value < 1:
        raise ValueError("progress interval_seconds must be a finite number of at least 1 second")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("progress interval_seconds must be a finite number of at least 1 second")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def local_progress_path(runtime_root: Path, attempt_id: str) -> Path:
    """Return the producer mailbox inside an Attempt-owned disposable directory."""
    return Path(runtime_root) / "progress" / identifier(attempt_id) / "latest.json"


def shared_progress_path(shared_root: Path, task_id: str, attempt_id: str) -> Path:
    return Path(shared_root) / "progress" / identifier(task_id) / f"{identifier(attempt_id)}.json"


def _progress_lock_path(shared_root: Path, task_id: str) -> Path:
    return Path(shared_root) / "locks" / "progress" / f"{identifier(task_id)}.lock"


def _local_path(cfg: Any, directory: str, attempt_id: str) -> Path:
    return Path(cfg.runtime_root) / directory / f"{identifier(attempt_id)}.json"


def record_progress_diagnostic(cfg: Any, attempt_id: str, reason: str) -> None:
    """Best-effort bounded policy/launch diagnostic after context creation."""
    try:
        if not any(
            _local_path(cfg, directory, attempt_id).exists()
            for directory in ("progress-contexts", "progress-v3-contexts")
        ):
            return
        path = _local_path(cfg, "progress-diagnostics", attempt_id)
        try:
            previous = read_advisory_snapshot(path)
            elapsed = (
                datetime.now(timezone.utc) - datetime.fromisoformat(previous["at"].replace("Z", "+00:00"))
            ).total_seconds()
            if elapsed < 60:
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_advisory_snapshot(
            path,
            {"attempt_id": attempt_id, "reason": str(reason)[:160], "at": _now()},
        )
    except Exception:
        pass


def resolve_progress_binding(cfg: Any, context: dict[str, Any]) -> dict[str, Any] | None:
    """Bind runner identity to current Attempt truth without mutating authority.

    ``None`` means superseded/cleaned. Transient incomplete authority raises so
    the local context survives for a later observation. Terminal publication
    clears ``current_attempt_id`` by qexp contract, therefore terminal history is
    joined by the preserved current Attempt number.
    """
    from .paths import attempt_path
    from .records import AttemptRecord
    from .store import read_json
    from .tasks import load_task

    task_id = identifier(context.get("task_id"))
    attempt_id = identifier(context.get("attempt_id"))
    try:
        task = load_task(cfg, task_id)
    except FileNotFoundError:
        return None
    if task.control.get("cleanup_operation_id") or task.control.get("cleanup_state"):
        return None
    number = task.attempt_control.get("current_attempt_number")
    if type(number) is not int or number != context.get("attempt_number"):
        return None
    task_terminal = task.state["projection"] in _TERMINAL
    current_attempt_id = task.attempt_control.get("current_attempt_id")
    if task_terminal:
        if current_attempt_id not in {None, attempt_id}:
            return None
    elif current_attempt_id != attempt_id:
        return None
    attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, number)))
    if attempt.attempt_id != attempt_id or attempt.task_id != task_id or attempt.machine_name != cfg.machine_name:
        return None
    if context.get("machine_name") != attempt.machine_name or context.get("launch_id") != attempt.authorization.get(
        "launch_id"
    ):
        return None
    for key in ("wrapper_pid", "wrapper_start_time_ticks"):
        if type(context.get(key)) is not int or attempt.process.get(key) != context[key]:
            raise ValueError("progress process identity not yet verified")
    terminal = task_terminal and attempt.phase in _TERMINAL
    if task_terminal and not terminal:
        raise ValueError("terminal progress transition incomplete")
    if not terminal:
        claim = task.claim_control.get("active_claim") or {}
        if (
            task.state["projection"] != "running"
            or attempt.phase not in {"starting", "running"}
            or claim.get("attempt_id") != attempt_id
            or claim.get("fencing_token") != attempt.current_fencing_token
            or claim.get("machine_name") != cfg.machine_name
        ):
            raise ValueError("progress authority currently unavailable")
    return {
        **{key: context[key] for key in _IDENTITY},
        "fencing_token": attempt.current_fencing_token,
        "terminal": terminal,
    }


def _validate_projection(
    value: Any,
    identity: dict[str, Any],
    *,
    require_token: bool = False,
    require_generation: bool = False,
) -> dict[str, Any]:
    if not isinstance(value, dict) or type(value.get("protocol_version")) is not int or value["protocol_version"] != 1:
        raise ValueError("unsupported progress snapshot")
    expected = {
        "protocol_version",
        *_IDENTITY,
        "registration_generation",
        "fencing_token",
        "source_update_id",
        "sequence",
        "reported_at",
        "advanced_at",
        "progress",
    }
    if set(value) != expected or not isinstance(value.get("progress"), dict):
        raise ValueError("invalid progress snapshot fields")
    if any(value.get(key) != identity.get(key) for key in _IDENTITY):
        raise ValueError("progress snapshot identity mismatch")
    identifier(value.get("registration_generation"))
    if require_generation and value["registration_generation"] != identity.get("registration_generation"):
        raise ValueError("superseded progress registration generation")
    if type(value.get("fencing_token")) is not int:
        raise ValueError("invalid progress fencing token")
    if require_token and value["fencing_token"] != identity.get("fencing_token"):
        raise ValueError("superseded progress snapshot")
    if type(value.get("sequence")) is not int or value["sequence"] < 1:
        raise ValueError("invalid progress sequence")
    for key in ("reported_at", "advanced_at"):
        if not isinstance(value[key], str):
            raise ValueError("invalid progress timestamp")
        stamp = datetime.fromisoformat(value[key].replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError("progress timestamp must have a timezone")
    normalized = validate_payload({**value["progress"], "protocol_version": 1, "update_id": value["source_update_id"]})
    if any(key in value["progress"] for key in ("protocol_version", "update_id")):
        raise ValueError("invalid nested progress payload")
    result = dict(value)
    result["progress"] = {key: item for key, item in normalized.items() if key not in {"protocol_version", "update_id"}}
    return result


def _mailbox_signature(path: Path) -> tuple[int, int, int, int] | None:
    """Return a cheap regular-file witness; ``None`` means metadata is ambiguous."""
    try:
        info = path.lstat()
    except OSError:
        return None
    import stat

    if not stat.S_ISREG(info.st_mode):
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _attempt_offset(attempt_id: str, interval: float) -> float:
    import hashlib

    digest = hashlib.sha256(attempt_id.encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / 2**64
    return fraction * interval


def _initial_deadline(attempt_id: str, now: float, interval: float) -> float:
    """Defer at least one interval and spread subsequent ordinary work."""
    return now + interval + _attempt_offset(attempt_id, interval)


def _next_deadline(deadline: float, now: float, interval: float) -> float:
    """Advance on the existing phase while skipping every missed slot."""
    if not math.isfinite(deadline):
        return float("inf")
    target = now + interval
    if not math.isfinite(target):
        return float("inf")
    ratio = (target - deadline) / interval
    rounded = round(ratio)
    steps = max(
        1,
        rounded if math.isclose(ratio, rounded, rel_tol=1e-12, abs_tol=1e-12) else math.ceil(ratio),
    )
    candidate = deadline + steps * interval
    if not math.isfinite(candidate):
        return float("inf")
    return max(candidate, target)


def _running_registration_generation(cfg: Any, machine_name: str) -> str:
    from .paths import machine_registration_path
    from .store import read_json

    registration = read_json(machine_registration_path(cfg.shared_root, machine_name)).get("registration", {})
    generation = identifier(registration.get("generation"))
    if registration.get("state") in {"superseded", "retired"}:
        raise ValueError("progress machine registration is superseded")
    return generation


def _unlink_record(path: Path, removed: list[str]) -> None:
    try:
        path.unlink()
        removed.append(str(path))
    except OSError:
        # Advisory cleanup must never block authoritative Task cleanup.
        pass


def cleanup_local_progress(cfg: Any, task_id: str, attempt_ids: set[str]) -> list[str]:
    """Best-effort removal of local advisory state without TOCTOU failures."""
    removed: list[str] = []
    contexts = Path(cfg.runtime_root) / "progress-contexts"
    try:
        context_paths = list(contexts.glob("*.json")) if contexts.is_dir() else []
    except OSError:
        context_paths = []
    for path in context_paths:
        try:
            if read_advisory_snapshot(path).get("task_id") == task_id:
                attempt_ids.add(identifier(path.stem))
        except (OSError, ValueError, TypeError):
            continue
    for attempt_id in attempt_ids:
        _unlink_record(_local_path(cfg, "progress-contexts", attempt_id), removed)
        mailbox_dir = local_progress_path(cfg.runtime_root, attempt_id).parent
        try:
            existed = mailbox_dir.exists()
            shutil.rmtree(mailbox_dir, ignore_errors=True)
            if existed and not mailbox_dir.exists():
                removed.append(str(mailbox_dir))
        except OSError:
            pass
        for directory in ("progress-observed", "progress-diagnostics", "progress-coordinator/v1"):
            path = _local_path(cfg, directory, attempt_id)
            _unlink_record(path, removed)
            try:
                temporaries = list(path.parent.glob(f".{path.name}.*"))
            except OSError:
                temporaries = []
            for temporary in temporaries:
                _unlink_record(temporary, removed)
    return removed


def cleanup_shared_progress(cfg: Any, task_id: str) -> list[str]:
    """Fence shared projection removal, but never fail authoritative cleanup."""
    try:
        directory = Path(cfg.shared_root) / "progress" / identifier(task_id)
        with exclusive(_progress_lock_path(cfg.shared_root, task_id)):
            existed = directory.exists()
            shutil.rmtree(directory, ignore_errors=True)
            return [str(directory)] if existed and not directory.exists() else []
    except (OSError, RuntimeError, ValueError):
        return []
