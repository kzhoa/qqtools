"""Machine-local evidence and private log capture for qexp agents."""

from __future__ import annotations

import errno
import faulthandler
import fcntl
import json
import os
import re
import stat
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterator

from ....version import __version__
from ..infrastructure.filesystem import open_directory_nofollow
from ..infrastructure.host import host_instance_id
from ..infrastructure.process import read_process_identity
from ..runtime.directory_capture import directory_stream
from ..runtime.paths import machine_project_paths, machine_runtime_paths
from ..runtime.store import atomic_replace, read_regular_json_limited, read_regular_json_limited_at

DEFAULT_LOG_MAX_BYTES = 10 * 1024 * 1024
MIN_LOG_MAX_BYTES = 64 * 1024
MAX_LOG_MAX_BYTES = 1024 * 1024 * 1024
_TMP_ROOT = Path("/tmp")
_MAX_DIAGNOSTIC_BYTES = 128 * 1024
_MAX_TEXT_LENGTH = 160
_MAX_EVICTION_COUNT = (1 << 31) - 1
_COMPONENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z", re.ASCII)
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)
_SAFE_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:-]{1,96}\Z", re.ASCII)
_TIMESTAMP_RE = re.compile(r"[0-9TZ:+.\-]{1,40}\Z", re.ASCII)
_PHASE_RANK = {"starting": 0, "active": 1, "stopping": 2, "stopped": 3}
_AGENT_FIELDS = {
    "phase",
    "admitted",
    "pid",
    "pid_start_time_ticks",
    "capture_health",
    "capture_error",
    "stop_reason",
    "handled_signal",
    "primary_exception",
    "cleanup_outcome",
    "cleanup_steps",
    "finalized_at",
    "control_plane",
}
_LAUNCHER_FIELDS = {
    "startup_outcome",
    "observed_at",
    "timeout_trigger",
    "timeout_triggered_at",
    "signal_attempts",
    "wait_status",
}
_OBSERVER_FIELDS = {"liveness", "observed_at", "reason", "coverage", "abnormal_exit_unknown"}


def parse_log_size(value: str | int) -> int:
    """Parse bytes or an exact binary unit, enforcing the supported range."""
    if type(value) is int:
        size = value
    elif isinstance(value, str):
        match = re.fullmatch(r"([0-9]+)(KiB|MiB|GiB)?", value, re.ASCII)
        if match is None:
            raise ValueError("log size must be decimal bytes or an integer followed by KiB, MiB, or GiB")
        amount = int(match.group(1), 10)
        unit = match.group(2)
        size = amount * {None: 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}[unit]
    else:
        raise ValueError("log size must be a string or integer")
    if not MIN_LOG_MAX_BYTES <= size <= MAX_LOG_MAX_BYTES:
        raise ValueError(f"log size must be between {MIN_LOG_MAX_BYTES} and {MAX_LOG_MAX_BYTES} bytes")
    return size


def format_log_size(value: int) -> str:
    """Render an exact binary size with its byte count."""
    if type(value) is not int or value < 0:
        raise ValueError("log size must be a nonnegative integer")
    for unit, factor in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if value and value % factor == 0:
            return f"{value // factor} {unit} ({value} bytes)"
    return f"{value} bytes"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _safe_token(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    bounded = value[:96]
    return bounded if _SAFE_TOKEN_RE.fullmatch(bounded) else None


def _safe_timestamp(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    bounded = value[:40]
    return bounded if _TIMESTAMP_RE.fullmatch(bounded) else None


def _safe_int(value: object, *, minimum: int = 0, maximum: int = (1 << 63) - 1) -> int | None:
    if type(value) is not int or value < minimum or value > maximum:
        return None
    return value


def bounded_exception_evidence(exc: BaseException) -> dict[str, Any]:
    """Return the exception type and final traceback location, without its message."""
    result: dict[str, Any] = {"exception_type": type(exc).__name__[:_MAX_TEXT_LENGTH]}
    try:
        frames = traceback.extract_tb(exc.__traceback__) if exc.__traceback__ else []
    except (ValueError, OSError):
        frames = []
    if frames:
        frame = frames[-1]
        result.update(
            filename=Path(frame.filename).name[:_MAX_TEXT_LENGTH],
            function=frame.name[:_MAX_TEXT_LENGTH],
            line=_safe_int(frame.lineno),
        )
    return result


@dataclass(slots=True)
class PreparedAgentDiagnostics:
    instance_id: str
    startup_sequence: int
    log_path: Path
    handle: BinaryIO | None
    capture_mode: str
    capture_health: str
    error: str | None
    reconciliation_degraded: bool

    def close(self) -> None:
        if self.handle is not None:
            try:
                self.handle.close()
            except OSError:
                pass
            self.handle = None


def _valid_component(value: object, label: str) -> str:
    if not isinstance(value, str) or not _COMPONENT_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"{label} is not a safe path component")
    return value


def _runtime_identity(runtime: Any, *, runtime_id: str | None = None) -> tuple[Path, str, str]:
    root = Path(runtime.root).expanduser().resolve()
    runtime_id = runtime.instance_id if runtime_id is None else runtime_id
    if not isinstance(runtime_id, str) or not runtime_id:
        raise ValueError("runtime.instance_id must be a non-empty string")
    runtime_key = sha256(f"{root}\0{runtime_id}".encode("utf-8")).hexdigest()
    return root, runtime_id, runtime_key


def _mode(value: int) -> int:
    return stat.S_IMODE(value)


def _check_private_directory_fd(fd: int) -> None:
    info = os.fstat(fd)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or _mode(info.st_mode) != 0o700:
        raise PermissionError("private log directory ownership or mode is invalid")


def _open_tmp_root() -> int:
    root = Path(_TMP_ROOT)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(root, flags)
    if not stat.S_ISDIR(os.fstat(fd).st_mode):
        os.close(fd)
        raise NotADirectoryError("configured temporary root is not a directory")
    os.set_inheritable(fd, False)
    return fd


def _open_private_child(parent_fd: int, name: str, *, create: bool) -> int:
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            pass
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    child_fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        info = os.fstat(child_fd)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError("private log directory ownership is invalid")
        os.fchmod(child_fd, 0o700)
        _check_private_directory_fd(child_fd)
        os.set_inheritable(child_fd, False)
        return child_fd
    except BaseException:
        os.close(child_fd)
        raise


def _log_directory_fd(log_path: Path, *, create: bool) -> int:
    root = Path(_TMP_ROOT)
    try:
        relative = log_path.parent.relative_to(root)
    except ValueError as exc:
        raise ValueError("agent log path is outside the configured /tmp root") from exc
    parts = relative.parts
    if len(parts) != 3 or parts[0] != f"qqtools-qexp-{os.getuid()}" or not _DIGEST_RE.fullmatch(parts[1]):
        raise ValueError("agent log path has an invalid private hierarchy")
    _valid_component(parts[2], "instance_id")
    current = _open_tmp_root()
    try:
        for part in parts:
            child = _open_private_child(current, part, create=create)
            os.close(current)
            current = child
        return current
    except BaseException:
        os.close(current)
        raise


def _open_log_file(log_path: Path) -> BinaryIO:
    directory_fd = _log_directory_fd(log_path, create=True)
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(log_path.name, flags, 0o600, dir_fd=directory_fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            os.close(fd)
            raise PermissionError("agent log must be a regular file owned by this user")
        os.fchmod(fd, 0o600)
        os.set_inheritable(fd, False)
        path_info = os.stat(log_path.name, dir_fd=directory_fd, follow_symlinks=False)
        if not stat.S_ISREG(path_info.st_mode) or (path_info.st_dev, path_info.st_ino) != (info.st_dev, info.st_ino):
            os.close(fd)
            raise PermissionError("agent log path changed during open")
        return os.fdopen(fd, "ab", buffering=0)
    finally:
        os.close(directory_fd)


def _expected_log_path(runtime_key: str, instance_id: str) -> Path:
    return Path(_TMP_ROOT) / f"qqtools-qexp-{os.getuid()}" / runtime_key / instance_id / "agent.log"


def _ensure_runtime_diagnostic_dirs(runtime: Any) -> dict[str, Path]:
    paths = _runtime_paths(runtime)
    for key in ("diagnostics", "diagnostic_instances"):
        path = paths[key]
        path.mkdir(parents=True, exist_ok=True)
        info = os.lstat(path)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError("machine diagnostic directory ownership is invalid")
    return paths


def _runtime_paths(runtime: Any) -> dict[str, Path]:
    return runtime.paths if hasattr(runtime, "paths") else machine_runtime_paths(Path(runtime.root))


def _runtime_diagnostic_dirs_valid(paths: dict[str, Path]) -> bool:
    try:
        for key in ("diagnostics", "diagnostic_instances"):
            info = os.lstat(paths[key])
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
                return False
        return True
    except OSError:
        return False


def _default_metadata(runtime_id: str, next_sequence: int = 1) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "runtime_id": runtime_id,
        "next_startup_sequence": max(1, next_sequence),
        "coverage": {
            "evicted_count": 0,
            "first_evicted_sequence": None,
            "last_evicted_sequence": None,
            "terminal_evicted_through": 0,
            "unresolved_evicted_through": 0,
        },
    }


def _read_json_file(path: Path, *, max_bytes: int = _MAX_DIAGNOSTIC_BYTES) -> dict[str, Any] | None:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, OSError):
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_size > max_bytes:
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            encoded = handle.read(max_bytes + 1)
        if len(encoded) > max_bytes:
            return None
        value = json.loads(encoded.decode("utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, UnicodeError, ValueError, TypeError):
        return None
    finally:
        os.close(fd)


def _write_json(path: Path, value: dict[str, Any]) -> bool:
    try:
        result = atomic_replace(path, value)
        return result is not None
    except (OSError, TypeError, ValueError):
        return False


def _instance_record_path(paths: dict[str, Path], instance_id: str) -> Path:
    return paths["diagnostic_instances"] / f"{_valid_component(instance_id, 'instance_id')}.json"


def _read_record(runtime: Any, instance_id: str) -> dict[str, Any] | None:
    try:
        paths = _runtime_paths(runtime)
        if not _runtime_diagnostic_dirs_valid(paths):
            return None
        return _read_json_file(_instance_record_path(paths, instance_id))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def read_diagnostic_record(runtime: Any, instance_id: str) -> dict[str, Any] | None:
    """Read one retained, identity-matching agent diagnostic record."""
    try:
        _, runtime_id, _ = _runtime_identity(runtime)
        record = _read_record(runtime, instance_id)
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    if (
        record is None
        or record.get("schema_version") != 1
        or record.get("runtime_id") != runtime_id
        or record.get("instance_id") != instance_id
    ):
        return None
    return record


@contextmanager
def _diagnostic_lock(runtime: Any) -> Iterator[bool]:
    """Acquire the independent diagnostic lock for at most one second."""
    fd: int | None = None
    acquired = False
    try:
        paths = _ensure_runtime_diagnostic_dirs(runtime)
        lock_path = paths["diagnostic_lock"]
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        parent_info = os.lstat(lock_path.parent)
        if not stat.S_ISDIR(parent_info.st_mode) or parent_info.st_uid != os.getuid():
            raise PermissionError("diagnostic lock directory ownership is invalid")
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(lock_path, flags, 0o600)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise PermissionError("diagnostic lock ownership is invalid")
        os.fchmod(fd, 0o600)
        os.set_inheritable(fd, False)
        deadline = time.monotonic() + 1.0
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN} or time.monotonic() >= deadline:
                    break
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
    except (OSError, ValueError, KeyError, TypeError):
        acquired = False
    try:
        yield acquired
    finally:
        if fd is not None:
            if acquired:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)


def _record_files(paths: dict[str, Path]) -> list[Path]:
    try:
        if not _runtime_diagnostic_dirs_valid(paths):
            return []
        result = []
        with os.scandir(paths["diagnostic_instances"]) as entries:
            for entry in entries:
                if entry.name.endswith(".json") and _COMPONENT_RE.fullmatch(entry.name[:-5]):
                    try:
                        if entry.is_file(follow_symlinks=False):
                            result.append(Path(entry.path))
                    except OSError:
                        continue
        return sorted(result, key=lambda item: item.name)
    except OSError:
        return []


def _scan_records(runtime: Any, runtime_id: str) -> list[dict[str, Any]]:
    try:
        paths = _runtime_paths(runtime)
    except (OSError, KeyError, TypeError, AttributeError):
        return []
    records: list[dict[str, Any]] = []
    for path in _record_files(paths):
        record = _read_json_file(path)
        if (
            record is not None
            and record.get("schema_version") == 1
            and record.get("runtime_id") == runtime_id
            and isinstance(record.get("instance_id"), str)
            and type(record.get("startup_sequence")) is int
        ):
            records.append(record)
    return records


def _writers(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    writers = record.get("writers")
    if not isinstance(writers, dict):
        writers = {}
        record["writers"] = writers
    for name in ("agent", "launcher", "observer"):
        value = writers.get(name)
        if not isinstance(value, dict):
            value = {"revision": 0}
            writers[name] = value
        if type(value.get("revision")) is not int or value["revision"] < 0:
            value["revision"] = 0
    return writers


def _sanitize_exception(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    exception_type = value.get("exception_type")
    if not isinstance(exception_type, str):
        return None
    result: dict[str, Any] = {"exception_type": exception_type[:_MAX_TEXT_LENGTH]}
    filename = value.get("filename")
    function = value.get("function")
    line = _safe_int(value.get("line"), minimum=1)
    if isinstance(filename, str):
        result["filename"] = Path(filename).name[:_MAX_TEXT_LENGTH]
    if isinstance(function, str):
        result["function"] = function[:_MAX_TEXT_LENGTH]
    if line is not None:
        result["line"] = line
    return result


def _sanitize_liveness_transition(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    state = value.get("state")
    reason = _safe_token(value.get("reason_code"))
    observed_at = _safe_timestamp(value.get("observed_at"))
    cycle_sequence = _safe_int(value.get("cycle_sequence"), maximum=_MAX_EVICTION_COUNT)
    thread_alive = value.get("thread_alive")
    if (
        state not in {"stalled", "stopped"}
        or reason not in {"heartbeat_cycle_stalled", "heartbeat_thread_stopped"}
        or observed_at is None
        or cycle_sequence is None
        or type(thread_alive) is not bool
    ):
        return None
    return {
        "state": state,
        "reason_code": reason,
        "observed_at": observed_at,
        "cycle_sequence": cycle_sequence,
        "thread_alive": thread_alive,
    }


def _sanitize_cleanup_steps(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    result: dict[str, Any] = {}
    for key in sorted(value, key=lambda item: str(item))[:32]:
        step = _safe_token(key)
        if step is None:
            continue
        outcome = value[key]
        if isinstance(outcome, str):
            token = _safe_token(outcome)
            if token is not None:
                result[step] = token
        elif isinstance(outcome, dict):
            cleaned: dict[str, Any] = {}
            for field in ("outcome", "error_type"):
                token = _safe_token(outcome.get(field))
                if token is not None:
                    cleaned[field] = token
            if cleaned:
                result[step] = cleaned
    return result


def _sanitize_control_plane(value: object) -> dict[str, Any] | None:
    """Keep one compact, privacy-safe control-plane evidence projection."""
    if not isinstance(value, dict):
        return None
    result: dict[str, Any] = {}
    state = value.get("state")
    if state not in {"healthy", "retrying", "degraded", "stalled", "stopped", "unknown"}:
        return None
    result["state"] = state
    for key in ("last_success_at", "last_failure_at"):
        timestamp = _safe_timestamp(value.get(key))
        if timestamp is not None:
            result[key] = timestamp
        elif key in value and value[key] is not None:
            return None
    maximum = _safe_int(value.get("maximum_consecutive_failures"), maximum=_MAX_EVICTION_COUNT)
    if maximum is None:
        return None
    result["maximum_consecutive_failures"] = maximum
    if "last_failure" in value:
        failure = value["last_failure"]
        if failure is None:
            result["last_failure"] = None
        else:
            cleaned_failure = _sanitize_exception(failure)
            if not isinstance(failure, dict):
                return None
            reason = _safe_token(failure.get("reason_code"))
            cycle_sequence = _safe_int(failure.get("cycle_sequence"), maximum=_MAX_EVICTION_COUNT)
            if reason is None or cycle_sequence is None or type(failure.get("sanitized")) is not bool:
                return None
            cleaned_failure = {
                "reason_code": reason,
                "cycle_sequence": cycle_sequence,
                "sanitized": failure["sanitized"],
            }
            if "exception_type" in failure:
                exception = _sanitize_exception(failure)
                if exception is None:
                    return None
                for key in ("exception_type", "filename", "function", "line"):
                    if key in exception:
                        cleaned_failure[key] = exception[key]
            result["last_failure"] = cleaned_failure
    if "last_liveness_failure" in value:
        liveness_failure = value["last_liveness_failure"]
        if liveness_failure is None:
            result["last_liveness_failure"] = None
        else:
            cleaned_liveness = _sanitize_liveness_transition(liveness_failure)
            if cleaned_liveness is None:
                return None
            result["last_liveness_failure"] = cleaned_liveness
    coverage = _safe_int(value.get("coverage_loss_count"), maximum=_MAX_EVICTION_COUNT)
    if coverage is None:
        return None
    result["coverage_loss_count"] = coverage
    if "coverage_degraded" in value:
        coverage_degraded = value["coverage_degraded"]
        if type(coverage_degraded) is not bool:
            return None
        result["coverage_degraded"] = coverage_degraded
    return result


def _sanitize_signal_attempts(value: object) -> list[dict[str, Any]] | None:
    if not isinstance(value, list):
        return None
    result: list[dict[str, Any]] = []
    for attempt in value[-8:]:
        if not isinstance(attempt, dict):
            continue
        signal_number = _safe_int(attempt.get("signal"), minimum=1, maximum=255)
        attempted_at = _safe_timestamp(attempt.get("attempted_at"))
        if signal_number is None:
            continue
        item: dict[str, Any] = {"signal": signal_number}
        if attempted_at is not None:
            item["attempted_at"] = attempted_at
        if type(attempt.get("delivered")) is bool:
            item["delivered"] = attempt["delivered"]
        error_type = _safe_token(attempt.get("error_type"))
        if error_type is not None:
            item["error_type"] = error_type
        result.append(item)
    return result


def _sanitize_evidence(writer: str, evidence: dict[str, Any]) -> dict[str, Any]:
    allowed = {"agent": _AGENT_FIELDS, "launcher": _LAUNCHER_FIELDS, "observer": _OBSERVER_FIELDS}[writer]
    result: dict[str, Any] = {}
    for key in allowed:
        if key not in evidence:
            continue
        value = evidence[key]
        if writer == "agent":
            if key == "phase" and value in _PHASE_RANK:
                result[key] = value
            elif key == "admitted" and type(value) is bool:
                result[key] = value
            elif key == "pid":
                if value is None:
                    result[key] = None
                else:
                    number = _safe_int(value, minimum=1)
                    if number is not None:
                        result[key] = number
            elif key == "pid_start_time_ticks":
                if value is None:
                    result[key] = None
                else:
                    number = _safe_int(value)
                    if number is not None:
                        result[key] = number
            elif key == "capture_health" and value in {"healthy", "degraded", "unavailable"}:
                result[key] = value
            elif key == "capture_error":
                if value is None:
                    result[key] = None
                else:
                    token = _safe_token(value)
                    if token is not None:
                        result[key] = token
            elif key == "stop_reason":
                token = _safe_token(value)
                if token is not None:
                    result[key] = token
            elif key == "handled_signal":
                number = _safe_int(value, minimum=1, maximum=255)
                if number is not None:
                    result[key] = number
            elif key == "primary_exception":
                cleaned = _sanitize_exception(value)
                if cleaned is not None:
                    result[key] = cleaned
            elif key == "cleanup_outcome" and value in {"pending", "succeeded", "failed", "unknown"}:
                result[key] = value
            elif key == "cleanup_steps":
                cleaned_steps = _sanitize_cleanup_steps(value)
                if cleaned_steps is not None:
                    result[key] = cleaned_steps
            elif key == "finalized_at":
                timestamp = _safe_timestamp(value)
                if timestamp is not None:
                    result[key] = timestamp
            elif key == "control_plane":
                cleaned = _sanitize_control_plane(value)
                if cleaned is not None:
                    result[key] = cleaned
        elif writer == "launcher":
            if key == "startup_outcome" and value in {"spawn_failed", "started", "timed_out", "exited"}:
                result[key] = value
            elif key in {"observed_at", "timeout_triggered_at"}:
                timestamp = _safe_timestamp(value)
                if timestamp is not None:
                    result[key] = timestamp
            elif key == "timeout_trigger":
                token = _safe_token(value)
                if token is not None:
                    result[key] = token
            elif key == "signal_attempts":
                attempts = _sanitize_signal_attempts(value)
                if attempts is not None:
                    result[key] = attempts
            elif key == "wait_status":
                if value is None:
                    result[key] = None
                else:
                    number = _safe_int(value, minimum=-(1 << 31), maximum=(1 << 31) - 1)
                    if number is not None:
                        result[key] = number
        else:
            if key == "liveness" and value in {"present", "absent", "unknown", "liveness_unknown"}:
                result[key] = value
            elif key == "observed_at":
                timestamp = _safe_timestamp(value)
                if timestamp is not None:
                    result[key] = timestamp
            elif key == "reason":
                token = _safe_token(value)
                if token is not None:
                    result[key] = token
            elif key == "coverage" and isinstance(value, dict):
                cleaned_coverage: dict[str, Any] = {}
                for field in ("evicted_count", "first_evicted_sequence", "last_evicted_sequence"):
                    number = _safe_int(value.get(field))
                    if number is not None:
                        cleaned_coverage[field] = number
                if cleaned_coverage:
                    result[key] = cleaned_coverage
            elif key == "abnormal_exit_unknown" and isinstance(value, dict):
                observed_at = _safe_timestamp(value.get("observed_at"))
                result[key] = {"observed_at": observed_at} if observed_at is not None else {}
    return result


def _merge_cleanup_steps(old: object, new: object) -> dict[str, Any]:
    merged = dict(old) if isinstance(old, dict) else {}
    if not isinstance(new, dict):
        return merged
    for step, outcome in new.items():
        previous = merged.get(step)
        if isinstance(previous, dict) and isinstance(outcome, dict):
            prior_outcome = previous.get("outcome")
            next_outcome = outcome.get("outcome")
            if prior_outcome in {"succeeded", "failed", "unknown"} and next_outcome == "pending":
                continue
            merged[step] = {**previous, **outcome}
        elif isinstance(previous, str) and previous in {"succeeded", "failed", "unknown"} and outcome == "pending":
            continue
        else:
            merged[step] = outcome
    return dict(sorted(merged.items())[:32])


def _merge_writer_evidence(writer: str, current: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(current)
    for key, value in incoming.items():
        if writer == "agent":
            if key == "phase":
                old_phase = merged.get(key)
                if old_phase not in _PHASE_RANK or _PHASE_RANK[value] >= _PHASE_RANK[old_phase]:
                    merged[key] = value
            elif key == "admitted":
                merged[key] = bool(merged.get(key)) or value
            elif key in {"pid", "pid_start_time_ticks"}:
                previous = merged.get(key)
                if value is not None and (previous is None or previous == value):
                    merged[key] = value
            elif key == "stop_reason":
                merged.setdefault(key, value)
            elif key in {"handled_signal", "primary_exception", "finalized_at"}:
                if key not in merged:
                    merged[key] = value
            elif key == "cleanup_outcome":
                previous = merged.get(key)
                if previous not in {"succeeded", "failed", "unknown"} or value != "pending":
                    merged[key] = value
            elif key == "cleanup_steps":
                merged[key] = _merge_cleanup_steps(merged.get(key), value)
            elif key == "control_plane":
                merged[key] = value
            else:
                merged[key] = value
        elif key == "signal_attempts":
            attempts = merged.get(key, [])
            combined = [*attempts, *value] if isinstance(attempts, list) else list(value)
            unique = {json.dumps(item, sort_keys=True): item for item in combined}
            merged[key] = sorted(unique.values(), key=lambda item: (item.get("attempted_at", ""), item["signal"]))[-8:]
        elif key == "wait_status" and merged.get(key) is not None and value is None:
            continue
        elif key == "abnormal_exit_unknown" and merged.get(key):
            continue
        else:
            merged[key] = value
    return merged


def _project_agent_fields(record: dict[str, Any], agent: dict[str, Any]) -> None:
    phase = agent.get("phase")
    if phase in _PHASE_RANK:
        old_phase = record.get("phase")
        if old_phase not in _PHASE_RANK or _PHASE_RANK[phase] >= _PHASE_RANK[old_phase]:
            record["phase"] = phase
    record["admitted"] = bool(record.get("admitted")) or bool(agent.get("admitted"))
    for key in ("pid", "pid_start_time_ticks"):
        if record.get(key) is None and agent.get(key) is not None:
            record[key] = agent[key]
    if agent.get("capture_health") in {"healthy", "degraded", "unavailable"}:
        record["capture_health"] = agent["capture_health"]
    if agent.get("capture_error") is not None:
        record["capture_error"] = agent["capture_error"]
    elif "capture_error" in agent or agent.get("capture_health") == "healthy":
        record.pop("capture_error", None)
    if isinstance(agent.get("control_plane"), dict):
        record["control_plane"] = dict(agent["control_plane"])


def _is_terminal(record: dict[str, Any]) -> bool:
    writers = record.get("writers", {})
    agent = writers.get("agent", {}) if isinstance(writers, dict) else {}
    launcher = writers.get("launcher", {}) if isinstance(writers, dict) else {}
    observer = writers.get("observer", {}) if isinstance(writers, dict) else {}
    return (
        (isinstance(agent, dict) and (agent.get("phase") == "stopped" or bool(agent.get("finalized_at"))))
        or (isinstance(launcher, dict) and type(launcher.get("wait_status")) is int)
        or (isinstance(observer, dict) and bool(observer.get("abnormal_exit_unknown")))
    )


def summarize_diagnostic_record(record: dict[str, Any]) -> dict[str, Any]:
    """Project a bounded primary exit summary from one versioned record."""
    writers = record.get("writers", {}) if isinstance(record, dict) else {}
    agent = writers.get("agent", {}) if isinstance(writers, dict) and isinstance(writers.get("agent"), dict) else {}
    launcher = (
        writers.get("launcher", {}) if isinstance(writers, dict) and isinstance(writers.get("launcher"), dict) else {}
    )
    observer = (
        writers.get("observer", {}) if isinstance(writers, dict) and isinstance(writers.get("observer"), dict) else {}
    )
    reason = agent.get("stop_reason")
    source = "agent" if reason else "unknown"
    if not reason and launcher.get("startup_outcome") in {"spawn_failed", "exited"}:
        reason, source = "startup_failed", "launcher"
    if not reason and observer.get("abnormal_exit_unknown"):
        reason, source = "abnormal_exit_unknown", "observer"
    summary: dict[str, Any] = {
        "instance_id": record.get("instance_id"),
        "startup_sequence": record.get("startup_sequence"),
        "reason": reason or "unknown",
        "source": source,
        "startup_outcome": launcher.get("startup_outcome"),
        "timeout_trigger": launcher.get("timeout_trigger"),
        "signal_attempts": launcher.get("signal_attempts", []),
        "wait_status": launcher.get("wait_status"),
        "termination_observation": (
            "abnormal_exit_unknown" if observer.get("abnormal_exit_unknown") else observer.get("liveness")
        ),
        "observed_at": observer.get("observed_at"),
        "cleanup_outcome": agent.get("cleanup_outcome"),
        "cleanup_steps": agent.get("cleanup_steps", {}),
        "handled_signal": agent.get("handled_signal"),
    }
    primary_exception = agent.get("primary_exception")
    if isinstance(primary_exception, dict):
        summary["primary_exception"] = {
            key: primary_exception[key]
            for key in ("exception_type", "filename", "function", "line")
            if key in primary_exception
        }
    if isinstance(agent.get("control_plane"), dict):
        summary["control_plane"] = dict(agent["control_plane"])
    return summary


def _metadata(runtime: Any, runtime_id: str, paths: dict[str, Path]) -> dict[str, Any]:
    value = _read_json_file(paths["diagnostic_metadata"])
    if (
        value is None
        or value.get("schema_version") != 1
        or value.get("runtime_id") != runtime_id
        or type(value.get("next_startup_sequence")) is not int
    ):
        max_sequence = max(
            (record["startup_sequence"] for record in _scan_records(runtime, runtime_id)),
            default=0,
        )
        return _default_metadata(runtime_id, max_sequence + 1)
    coverage = value.get("coverage")
    if not isinstance(coverage, dict):
        value["coverage"] = _default_metadata(runtime_id)["coverage"]
    else:
        defaults = _default_metadata(runtime_id)["coverage"]
        for key, default in defaults.items():
            if key not in coverage or (key == "evicted_count" and type(coverage.get(key)) is not int):
                coverage[key] = default
    return value


def _record_from_path(path: Path, runtime_id: str) -> dict[str, Any] | None:
    record = _read_json_file(path)
    if record is None or record.get("runtime_id") != runtime_id or record.get("schema_version") != 1:
        return None
    return record


def _refresh_last_exit_locked(runtime: Any, runtime_id: str, paths: dict[str, Path]) -> bool:
    records = [
        record
        for record in _scan_records(runtime, runtime_id)
        if record.get("admitted") is True and _is_terminal(record)
    ]
    if not records:
        return True
    latest = max(records, key=lambda item: item["startup_sequence"])
    summary = summarize_diagnostic_record(latest)
    old = _read_json_file(paths["diagnostic_last_exit"])
    old_sequence = old.get("startup_sequence", -1) if old and old.get("runtime_id") == runtime_id else -1
    sequence = latest["startup_sequence"]
    if type(old_sequence) is int and old_sequence > sequence:
        return True
    value = {
        "schema_version": 1,
        "runtime_id": runtime_id,
        "instance_id": latest["instance_id"],
        "startup_sequence": sequence,
        "summary": summary,
        "refreshed_at": _utc_now(),
    }
    return _write_json(paths["diagnostic_last_exit"], value)


def _reconcile_record(runtime: Any, record: dict[str, Any], runtime_id: str) -> tuple[str, bool]:
    if record.get("runtime_id") != runtime_id or _is_terminal(record):
        return ("terminal" if _is_terminal(record) else "unknown"), True
    writers = record.get("writers", {})
    agent = writers.get("agent", {}) if isinstance(writers, dict) else {}
    pid = record.get("pid") if record.get("pid") is not None else agent.get("pid")
    ticks = record.get("pid_start_time_ticks")
    if ticks is None:
        ticks = agent.get("pid_start_time_ticks")
    if record.get("host_id") != host_instance_id():
        state, reason = "unknown", "host_identity_mismatch"
    elif type(pid) is not int or pid <= 0 or type(ticks) is not int or ticks < 0:
        state, reason = "unknown", "identity_missing"
    else:
        observation = read_process_identity(pid)
        if observation.state == "absent":
            state, reason = "absent", "verified_absence"
        elif observation.state == "present" and observation.start_time_ticks != ticks:
            state, reason = "absent", "pid_reused"
        elif observation.state == "present":
            state, reason = "present", "identity_matches"
        else:
            state, reason = "unknown", "liveness_unknown"
    observer = writers.get("observer", {}) if isinstance(writers, dict) else {}
    if not isinstance(observer, dict):
        observer = {}
    if observer.get("liveness") != state or (state == "absent" and not observer.get("abnormal_exit_unknown")):
        evidence: dict[str, Any] = {"liveness": state, "reason": reason, "observed_at": _utc_now()}
        if state == "absent":
            evidence["abnormal_exit_unknown"] = {"observed_at": evidence["observed_at"]}
        revision = observer.get("revision", 0)
        updated = _update_evidence_internal(
            runtime,
            instance_id=record["instance_id"],
            startup_sequence=record["startup_sequence"],
            writer="observer",
            revision=(revision + 1) if type(revision) is int else 1,
            evidence=evidence,
            runtime_id=runtime_id,
        )
        return state, updated
    return state, True


def _prune_locked(runtime: Any, runtime_id: str, paths: dict[str, Path], current_instance_id: str | None) -> int:
    records = _scan_records(runtime, runtime_id)
    terminal = sorted(
        (record for record in records if _is_terminal(record) and record.get("instance_id") != current_instance_id),
        key=lambda item: item["startup_sequence"],
    )
    unresolved = sorted(
        (record for record in records if not _is_terminal(record) and record.get("instance_id") != current_instance_id),
        key=lambda item: item["startup_sequence"],
    )
    candidates = [(record, "terminal") for record in terminal[:-32]] + [
        (record, "unresolved") for record in unresolved[:-32]
    ]
    if not candidates:
        return 0
    meta = _metadata(runtime, runtime_id, paths)
    coverage = meta["coverage"]
    counted: list[tuple[dict[str, Any], str]] = []
    for record, category in sorted(candidates, key=lambda item: item[0]["startup_sequence"]):
        sequence = record["startup_sequence"]
        watermark_key = f"{category}_evicted_through"
        watermark = coverage.get(watermark_key, 0)
        if type(watermark) is not int:
            watermark = 0
        if sequence > watermark:
            counted.append((record, category))
            coverage[watermark_key] = sequence
    if counted:
        coverage["evicted_count"] = min(_MAX_EVICTION_COUNT, max(0, coverage.get("evicted_count", 0)) + len(counted))
        sequences = [record["startup_sequence"] for record, _ in counted]
        prior_min = coverage.get("first_evicted_sequence")
        prior_max = coverage.get("last_evicted_sequence")
        coverage["first_evicted_sequence"] = min(sequences + ([prior_min] if type(prior_min) is int else []))
        coverage["last_evicted_sequence"] = max(sequences + ([prior_max] if type(prior_max) is int else []))
    if not _write_json(paths["diagnostic_metadata"], meta):
        return 0
    removed = 0
    for record, _category in candidates:
        try:
            path = _instance_record_path(paths, record["instance_id"])
            info = os.lstat(path)
            if stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid():
                path.unlink()
                removed += 1
        except (OSError, ValueError):
            continue
    return removed


def reconcile_agent_diagnostics(runtime: Any, *, current_instance_id: str | None = None) -> dict[str, Any]:
    """Reconcile retained process identities, refresh last exit, then prune history."""
    try:
        _root, runtime_id, _key = _runtime_identity(runtime)
        paths = _ensure_runtime_diagnostic_dirs(runtime)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"available": False, "reconciled": False, "coverage": {"evicted_count": 0}}
    try:
        current_instance_id = _valid_component(current_instance_id, "instance_id") if current_instance_id else None
    except ValueError:
        current_instance_id = None
    unknown = 0
    unresolved = 0
    inspected = 0
    update_failures = 0
    records = sorted(_scan_records(runtime, runtime_id), key=lambda item: item["startup_sequence"])
    for record in records:
        if record.get("instance_id") == current_instance_id:
            continue
        state, updated = _reconcile_record(runtime, record, runtime_id)
        inspected += 1
        if not updated:
            update_failures += 1
        if state == "unknown":
            unknown += 1
        if state in {"unknown", "present"}:
            unresolved += 1
    with _diagnostic_lock(runtime) as acquired:
        if not acquired:
            return {"available": False, "reconciled": False, "coverage": {"evicted_count": 0}}
        refreshed = update_failures == 0 and _refresh_last_exit_locked(runtime, runtime_id, paths)
        pruned = _prune_locked(runtime, runtime_id, paths, current_instance_id) if refreshed else 0
        meta = _metadata(runtime, runtime_id, paths)
        return {
            "available": True,
            "reconciled": refreshed,
            "inspected": inspected,
            "liveness_unknown": unknown,
            "unresolved": unresolved,
            "update_failures": update_failures,
            "pruned": pruned,
            "coverage": dict(meta.get("coverage", {})),
        }


def _update_evidence_internal(
    runtime: Any,
    *,
    instance_id: str,
    startup_sequence: int,
    writer: str,
    revision: int,
    evidence: dict[str, Any],
    runtime_id: str | None = None,
) -> bool:
    if writer not in {"agent", "launcher", "observer"} or type(revision) is not int or revision < 0:
        return False
    try:
        _root, actual_runtime_id, _key = _runtime_identity(runtime)
        if runtime_id is not None and actual_runtime_id != runtime_id:
            return False
        paths = _ensure_runtime_diagnostic_dirs(runtime)
        record_path = _instance_record_path(paths, instance_id)
        sanitized = _sanitize_evidence(writer, evidence)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    with _diagnostic_lock(runtime) as acquired:
        if not acquired:
            return False
        record = _record_from_path(record_path, actual_runtime_id)
        if (
            record is None
            or record.get("instance_id") != instance_id
            or type(record.get("startup_sequence")) is not int
            or record.get("startup_sequence") != startup_sequence
        ):
            return False
        writers = _writers(record)
        owned = writers[writer]
        current_revision = owned["revision"]
        if revision < current_revision:
            return False
        if revision == current_revision:
            return True
        next_owned = _merge_writer_evidence(writer, owned, sanitized)
        next_owned["revision"] = revision
        writers[writer] = next_owned
        if writer == "agent":
            _project_agent_fields(record, next_owned)
        if not _write_json(record_path, record):
            return False
        if record.get("admitted") is True and _is_terminal(record):
            _refresh_last_exit_locked(runtime, actual_runtime_id, paths)
        return True


def update_diagnostic_evidence(
    runtime: Any,
    *,
    instance_id: str,
    startup_sequence: int,
    writer: str,
    revision: int,
    evidence: dict[str, Any],
) -> bool:
    """Merge one writer's bounded evidence into an existing retained record."""
    if not isinstance(evidence, dict):
        return False
    return _update_evidence_internal(
        runtime,
        instance_id=instance_id,
        startup_sequence=startup_sequence,
        writer=writer,
        revision=revision,
        evidence=evidence,
    )


def _record_initial(
    *,
    runtime_id: str,
    instance_id: str,
    startup_sequence: int,
    log_path: Path,
    capture_mode: str,
    capture_health: str,
    capture_error: str | None,
    log_max_bytes: int,
) -> dict[str, Any]:
    started_at = _utc_now()
    agent: dict[str, Any] = {
        "revision": 0,
        "phase": "starting",
        "admitted": False,
        "capture_health": capture_health,
    }
    if capture_error is not None:
        agent["capture_error"] = capture_error
    return {
        "schema_version": 1,
        "runtime_id": runtime_id,
        "host_id": host_instance_id(),
        "instance_id": instance_id,
        "startup_sequence": startup_sequence,
        "package_version": __version__,
        "started_at": started_at,
        "phase": "starting",
        "admitted": False,
        "pid": None,
        "pid_start_time_ticks": None,
        "log_path": str(log_path),
        "capture_mode": capture_mode,
        "capture_health": capture_health,
        "effective_log_max_bytes": log_max_bytes,
        "writers": {
            "agent": agent,
            "launcher": {"revision": 0},
            "observer": {"revision": 0},
        },
        **({"capture_error": capture_error} if capture_error is not None else {}),
    }


def prepare_agent_diagnostics(
    runtime: Any,
    *,
    instance_id: str,
    capture_mode: str,
    log_max_bytes: int,
) -> PreparedAgentDiagnostics:
    """Reconcile old evidence and prepare a private per-instance agent log."""
    instance_id = _valid_component(instance_id, "instance_id")
    if capture_mode not in {"detached", "foreground_managed_only"}:
        raise ValueError("capture_mode must be 'detached' or 'foreground_managed_only'")
    log_max_bytes = parse_log_size(log_max_bytes)
    runtime_available = True
    try:
        _root, runtime_id, runtime_key = _runtime_identity(runtime)
    except Exception:
        runtime_available = False
        runtime_id, runtime_key = "unavailable", sha256(b"unavailable").hexdigest()
    log_path = _expected_log_path(runtime_key, instance_id)
    reconciliation_ok = True
    try:
        if not runtime_available:
            raise RuntimeError("runtime identity is unavailable")
        result = reconcile_agent_diagnostics(runtime)
        reconciliation_ok = bool(result.get("reconciled", result.get("available", False)))
    except Exception:
        reconciliation_ok = False
    handle: BinaryIO | None = None
    capture_health = "healthy"
    capture_error: str | None = None
    try:
        handle = _open_log_file(log_path)
    except Exception as exc:
        capture_health = "degraded"
        capture_error = f"log_open_{type(exc).__name__}"[:96]
    if not reconciliation_ok:
        capture_health = "degraded"
        capture_error = "reconciliation_unavailable"
    startup_sequence = 0
    try:
        if not runtime_available:
            raise RuntimeError("runtime identity is unavailable")
        paths = _ensure_runtime_diagnostic_dirs(runtime)
        with _diagnostic_lock(runtime) as acquired:
            if acquired:
                meta = _metadata(runtime, runtime_id, paths)
                records = _scan_records(runtime, runtime_id)
                highest = max((item["startup_sequence"] for item in records), default=0)
                sequence = max(meta.get("next_startup_sequence", 1), highest + 1, 1)
                meta["next_startup_sequence"] = sequence + 1
                if _write_json(paths["diagnostic_metadata"], meta):
                    startup_sequence = sequence
                    record = _record_initial(
                        runtime_id=runtime_id,
                        instance_id=instance_id,
                        startup_sequence=sequence,
                        log_path=log_path,
                        capture_mode=capture_mode,
                        capture_health=capture_health,
                        capture_error=capture_error,
                        log_max_bytes=log_max_bytes,
                    )
                    record_path = _instance_record_path(paths, instance_id)
                    if record_path.exists():
                        startup_sequence = 0
                        capture_health = "degraded"
                        capture_error = "instance_record_already_exists"
                        if handle is not None:
                            handle.close()
                            handle = None
                    elif not _write_json(record_path, record):
                        startup_sequence = 0
                        capture_health = "degraded"
                        capture_error = "record_write_failed"
                else:
                    capture_health = "degraded"
                    capture_error = "metadata_write_failed"
    except Exception:
        capture_health = "degraded"
        capture_error = capture_error or "diagnostics_store_unavailable"
    return PreparedAgentDiagnostics(
        instance_id=instance_id,
        startup_sequence=startup_sequence,
        log_path=log_path,
        handle=handle,
        capture_mode=capture_mode,
        capture_health=capture_health,
        error=capture_error,
        reconciliation_degraded=not reconciliation_ok,
    )


def _private_log_available(log_path: object, runtime_key: str, instance_id: str) -> bool:
    expected = _expected_log_path(runtime_key, instance_id)
    try:
        if Path(log_path) != expected:
            return False
        directory_fd = _log_directory_fd(expected, create=False)
        try:
            info = os.stat(expected.name, dir_fd=directory_fd, follow_symlinks=False)
        finally:
            os.close(directory_fd)
        return stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and _mode(info.st_mode) == 0o600
    except (OSError, TypeError, ValueError):
        return False


def _valid_threshold(value: object) -> int | None:
    try:
        return parse_log_size(value) if type(value) is int else None
    except ValueError:
        return None


def _read_last_exit(paths: dict[str, Path], runtime_id: str) -> dict[str, Any] | None:
    value = _read_json_file(paths["diagnostic_last_exit"])
    if value is None or value.get("schema_version") != 1 or value.get("runtime_id") != runtime_id:
        return None
    if not isinstance(value.get("summary"), dict):
        return None
    return value


def diagnostics_status(
    runtime: Any,
    *,
    configured_log_max_bytes: int,
    active_identity: tuple[int, str, int] | None,
    runtime_id: str | None = None,
) -> dict[str, Any]:
    """Return bounded diagnostic facts without opening or scanning agent logs."""
    configured = _valid_threshold(configured_log_max_bytes)
    if configured is None:
        raise ValueError("configured_log_max_bytes is outside the supported range")
    try:
        _root, runtime_id, runtime_key = _runtime_identity(runtime, runtime_id=runtime_id)
        paths = _runtime_paths(runtime)
        if not _runtime_diagnostic_dirs_valid(paths):
            raise PermissionError("diagnostic directory ownership is invalid")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {
            "available": False,
            "state": "unavailable",
            "reason": "diagnostics_unavailable",
            "configured_log_max_bytes": configured,
            "configured_log_max_size": format_log_size(configured),
            "effective_log_max_bytes": None,
            "effective_log_max_size": None,
            "log_available": False,
            "last_exit": None,
            "last_exit_source": "unavailable",
            "coverage": {"evicted_count": 0},
        }
    records = _scan_records(runtime, runtime_id)
    chosen: dict[str, Any] | None = None
    if active_identity is not None and len(active_identity) == 3:
        _pid, active_instance_id, _ticks = active_identity
        chosen = next((item for item in records if item.get("instance_id") == active_instance_id), None)
    if chosen is None and records:
        chosen = max(records, key=lambda item: item["startup_sequence"])
    meta = _metadata(runtime, runtime_id, paths)
    coverage = dict(meta.get("coverage", {})) if isinstance(meta.get("coverage"), dict) else {"evicted_count": 0}
    last_exit_record = _read_last_exit(paths, runtime_id)
    last_exit_summary = last_exit_record.get("summary") if last_exit_record else None
    last_exit_seq = last_exit_record.get("startup_sequence") if last_exit_record else None
    newest_sequence = max((item["startup_sequence"] for item in records), default=0)
    last_exit_stale = type(last_exit_seq) is int and newest_sequence > last_exit_seq
    summary: dict[str, Any] | None = summarize_diagnostic_record(chosen) if chosen else None
    source = "record" if chosen else ("last_exit" if last_exit_summary else "unavailable")
    if summary is None and isinstance(last_exit_summary, dict):
        summary = dict(last_exit_summary)
    synthetic = False
    if (
        chosen is not None
        and chosen.get("host_id") == host_instance_id()
        and chosen.get("phase") in {"active", "stopping"}
    ):
        agent = chosen.get("writers", {}).get("agent", {})
        pid = chosen.get("pid") if chosen.get("pid") is not None else agent.get("pid")
        ticks = chosen.get("pid_start_time_ticks")
        if ticks is None:
            ticks = agent.get("pid_start_time_ticks")
        if type(pid) is int and pid > 0 and type(ticks) is int and ticks >= 0:
            observation = read_process_identity(pid)
            absent = observation.state == "absent" or (
                observation.state == "present" and observation.start_time_ticks != ticks
            )
            if absent:
                projected = dict(chosen)
                writers = {
                    name: dict(value) for name, value in chosen.get("writers", {}).items() if isinstance(value, dict)
                }
                observer = writers.setdefault("observer", {"revision": 0})
                observer["liveness"] = "absent"
                observer["reason"] = "verified_absence"
                observer["observed_at"] = _utc_now()
                observer["abnormal_exit_unknown"] = {"observed_at": observer["observed_at"]}
                projected["writers"] = writers
                summary = summarize_diagnostic_record(projected)
                source = "observer"
                synthetic = True
    current_sequence = chosen.get("startup_sequence") if chosen else newest_sequence or None
    is_historical = bool(chosen and active_identity is not None and chosen.get("instance_id") != active_identity[1])
    log_path = chosen.get("log_path") if chosen else None
    log_available = bool(chosen and _private_log_available(log_path, runtime_key, chosen["instance_id"]))
    effective = _valid_threshold(chosen.get("effective_log_max_bytes")) if chosen else None
    capture_mode = chosen.get("capture_mode") if chosen else None
    capture_health = chosen.get("capture_health") if chosen else "unavailable"
    return {
        "available": chosen is not None or last_exit_summary is not None,
        "state": "available" if chosen is not None or last_exit_summary is not None else "unavailable",
        "instance_id": chosen.get("instance_id")
        if chosen
        else (last_exit_record.get("instance_id") if last_exit_record else None),
        "startup_sequence": current_sequence,
        "log_path": log_path,
        "log_available": log_available,
        "configured_log_max_bytes": configured,
        "configured_log_max_size": format_log_size(configured),
        "effective_log_max_bytes": effective,
        "effective_log_max_size": format_log_size(effective) if effective is not None else None,
        "capture_mode": capture_mode,
        "capture_health": capture_health,
        "summary": summary,
        "summary_source": source,
        "summary_synthetic": synthetic,
        "last_exit": last_exit_summary,
        "last_exit_source": "last_exit" if last_exit_summary is not None else "unavailable",
        "last_exit_historical": last_exit_stale,
        "last_exit_stale": last_exit_stale,
        "historical": is_historical,
        "coverage": coverage,
    }


class AgentLogService:
    """Best-effort managed logging and detached stdout/stderr rotation."""

    def __init__(
        self,
        log_path: Path,
        *,
        max_bytes: int,
        capture_mode: str,
        health_callback: Callable[[str, str | None], None] | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.max_bytes = parse_log_size(max_bytes)
        if capture_mode not in {"detached", "foreground_managed_only"}:
            raise ValueError("capture_mode must be 'detached' or 'foreground_managed_only'")
        self.capture_mode = capture_mode
        self.health_callback = health_callback
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle: BinaryIO | None = None
        self._archive_sequence = 0
        self._health = "unavailable"
        self._error: str | None = "not_started"
        self._next_retry_at = 0.0
        self._retry_delay = 0.25
        self._started = False
        self._stopped = False
        self._descriptors_bound = False

    def _notify_health(self, health: str, error: str | None) -> None:
        callback = self.health_callback
        if callback is None or (health == self._health and error == self._error):
            return
        self._health, self._error = health, error
        try:
            callback(health, error)
        except Exception:
            pass

    def _open(self) -> bool:
        if self._handle is None and time.monotonic() < self._next_retry_at:
            return False
        if self._handle is not None:
            return True
        try:
            self._handle = _open_log_file(self.log_path)
            self._retry_delay = 0.25
            self._next_retry_at = 0.0
            return True
        except Exception as exc:
            self._schedule_retry(exc)
            return False

    def _schedule_retry(self, exc: BaseException) -> None:
        error = f"capture_io_{type(exc).__name__}"[:96]
        self._next_retry_at = time.monotonic() + self._retry_delay
        self._retry_delay = min(30.0, self._retry_delay * 2)
        self._notify_health("degraded", error)

    def _handle_matches_path(self) -> bool:
        if self._handle is None:
            return False
        try:
            current = os.fstat(self._handle.fileno())
            directory_fd = _log_directory_fd(self.log_path, create=True)
            try:
                path_info = os.stat(self.log_path.name, dir_fd=directory_fd, follow_symlinks=False)
            finally:
                os.close(directory_fd)
            return (
                stat.S_ISREG(path_info.st_mode)
                and path_info.st_uid == os.getuid()
                and _mode(path_info.st_mode) == 0o600
                and (current.st_dev, current.st_ino) == (path_info.st_dev, path_info.st_ino)
            )
        except OSError:
            return False

    def _archive_name(self, directory_fd: int) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        for _ in range(100000):
            self._archive_sequence += 1
            name = f"_agent_{timestamp}_{self._archive_sequence:06d}.log"
            try:
                os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except FileNotFoundError:
                return name
        raise FileExistsError("could not reserve a unique agent log archive name")

    def _bind_descriptors(self, handle: BinaryIO) -> None:
        os.dup2(handle.fileno(), 1, inheritable=True)
        os.dup2(handle.fileno(), 2, inheritable=True)
        self._descriptors_bound = True
        try:
            faulthandler.enable(file=sys.stderr, all_threads=True)
        except (RuntimeError, OSError, ValueError):
            pass

    def _rotate_locked(self) -> bool:
        if not self._open() or self._handle is None:
            return False
        try:
            self._handle.flush()
            current = os.fstat(self._handle.fileno())
            try:
                threshold = current.st_size >= self.max_bytes
            except OSError:
                threshold = False
            path_matches = self._handle_matches_path()
            if path_matches and not threshold:
                if self.capture_mode == "detached" and not self._descriptors_bound:
                    self._bind_descriptors(self._handle)
                self._notify_health("healthy", None)
                return True
            directory_fd = _log_directory_fd(self.log_path, create=True)
            try:
                temporary_name = f".agent-log-{uuid.uuid4().hex}.tmp"
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
                flags |= getattr(os, "O_NOFOLLOW", 0)
                new_fd = os.open(temporary_name, flags, 0o600, dir_fd=directory_fd)
                os.fchmod(new_fd, 0o600)
                os.set_inheritable(new_fd, False)
                new_handle = os.fdopen(new_fd, "ab", buffering=0)
                archive_name: str | None = None
                try:
                    try:
                        old_path = os.stat(self.log_path.name, dir_fd=directory_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        old_path = None
                    if old_path is not None:
                        if not stat.S_ISREG(old_path.st_mode) or old_path.st_uid != os.getuid():
                            raise PermissionError("active log path is not a regular owned file")
                        archive_name = self._archive_name(directory_fd)
                        os.rename(
                            self.log_path.name,
                            archive_name,
                            src_dir_fd=directory_fd,
                            dst_dir_fd=directory_fd,
                        )
                    os.replace(temporary_name, self.log_path.name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
                    old_handle = self._handle
                    self._handle = new_handle
                    if self.capture_mode == "detached":
                        self._descriptors_bound = False
                        self._bind_descriptors(new_handle)
                    marker = f"[qexp log rotation {_utc_now()} archive={archive_name or 'recreated'}]\n".encode()
                    new_handle.write(marker)
                    new_handle.flush()
                    try:
                        old_handle.close()
                    except OSError:
                        pass
                    self._retry_delay = 0.25
                    self._next_retry_at = 0.0
                    self._notify_health("healthy", None)
                    return True
                except BaseException:
                    if self._handle is not new_handle:
                        try:
                            new_handle.close()
                        except OSError:
                            pass
                    else:
                        try:
                            old_handle.close()
                        except (OSError, UnboundLocalError):
                            pass
                    raise
            finally:
                os.close(directory_fd)
        except Exception as exc:
            self._schedule_retry(exc)
            return False

    def _check_once(self) -> None:
        if time.monotonic() < self._next_retry_at:
            return
        with self._lock:
            if self._stopped:
                return
            self._rotate_locked()

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            self._check_once()

    def start(self) -> None:
        with self._lock:
            if self._started or self._stopped:
                return
            self._started = True
            if self._open() and self._handle is not None:
                if self.capture_mode == "detached":
                    try:
                        self._bind_descriptors(self._handle)
                    except Exception as exc:
                        self._schedule_retry(exc)
                    else:
                        self._notify_health("healthy", None)
                else:
                    self._notify_health("healthy", None)
            self._thread = threading.Thread(target=self._run, name="qexp-agent-log-rotation", daemon=True)
            self._thread.start()

    def write(self, text: str) -> bool:
        if not isinstance(text, str):
            return False
        payload = text.encode("utf-8", errors="replace")
        try:
            with self._lock:
                if self._stopped or not self._open() or self._handle is None:
                    return False
                self._handle.write(payload)
                return True
        except Exception as exc:
            self._schedule_retry(exc)
            return False

    def stop(self) -> bool:
        with self._lock:
            if self._stopped:
                return self._health == "healthy"
            self._stopped = True
            self._stop.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        stopped_cleanly = thread is None or not thread.is_alive()
        with self._lock:
            self._stopped = False
            stopped_cleanly = self._rotate_locked() and stopped_cleanly
            self._stopped = True
            if self._handle is not None:
                try:
                    self._handle.close()
                except OSError:
                    stopped_cleanly = False
                self._handle = None
        return stopped_cleanly


MAINTENANCE_BLOCKERS_FILENAME = "maintenance-blockers.json"
MAINTENANCE_BLOCKERS_SCHEMA_VERSION = 1
_MAINTENANCE_SCAN_LIMIT = 32
_MAINTENANCE_DESCRIPTOR_MAX_BYTES = 64 * 1024
_MAINTENANCE_SNAPSHOT_MAX_BYTES = 32 * 1024
_MAINTENANCE_PROJECT_MAX_ITEMS = 16
_MAINTENANCE_MAX_ITEMS = 8
_MAINTENANCE_SNAPSHOT_MAX_AGE_SECONDS = 300.0
_MAX_RECENT_RESET_SECONDS = 300.0


def _bounded_text(value: object, *, limit: int = _MAX_TEXT_LENGTH) -> str | None:
    if not isinstance(value, str) or not value or not value.isprintable():
        return None
    return value[:limit]


def _is_recent_timestamp(value: object, *, now: float | None = None, max_age_seconds: float) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return False
    current = time.time() if now is None else now
    age = current - parsed.timestamp()
    return 0.0 <= age <= max_age_seconds


def _extract_maintenance_item(
    record: object,
    *,
    default_project_id: str,
    allowed_states: Collection[str] | None = None,
) -> dict[str, Any] | None:
    if not isinstance(record, Mapping):
        return None
    identity = record.get("identity")
    if not isinstance(identity, Mapping):
        return None
    state = _bounded_text(record.get("state"), limit=32)
    if state is None:
        return None
    if allowed_states is not None and state not in allowed_states:
        return None
    retry_raw = record.get("retry_count")
    retry_count = retry_raw if type(retry_raw) is int and retry_raw >= 0 else 0
    failure = record.get("failure") if isinstance(record.get("failure"), Mapping) else None
    proof = record.get("retirement_proof") if isinstance(record.get("retirement_proof"), Mapping) else None
    if state not in {"intervention", "waiting"} and retry_count == 0 and failure is None:
        return None
    rec_project_id = _bounded_text(identity.get("project_id"), limit=256) or default_project_id
    kind = _bounded_text(identity.get("kind"), limit=64) or "unknown"
    target_id = _bounded_text(identity.get("target_id"), limit=160) or "unknown"
    work_generation = _bounded_text(identity.get("work_generation"), limit=160)
    phase = _bounded_text(record.get("phase"), limit=64)
    failure_code = _bounded_text(failure.get("code"), limit=96) if failure is not None else None
    if state == "intervention" and proof is not None:
        failure_code = _bounded_text(proof.get("code"), limit=96) or failure_code
    failure_type = _bounded_text(failure.get("type"), limit=64) if failure is not None else None
    if state == "intervention":
        failure_type = "Intervention"
    due_at = _safe_timestamp(record.get("due_at"))
    updated_at = _safe_timestamp(record.get("updated_at"))
    item: dict[str, Any] = {
        "project_id": rec_project_id,
        "kind": kind,
        "target_id": target_id,
        "state": state,
        "phase": phase,
        "retry_count": retry_count,
        "failure_code": failure_code,
        "failure_type": failure_type,
        "due_at": due_at,
        "updated_at": updated_at,
    }
    if work_generation is not None:
        item["work_generation"] = work_generation
    return item


def _completed_cleanup(record: Mapping[str, Any], shared_root: Path, project_id: str) -> bool:
    identity = record.get("identity")
    cursor = record.get("cursor")
    if not isinstance(identity, Mapping) or not isinstance(cursor, Mapping):
        return False
    task = cursor.get("operation_key")
    target = identity.get("target_id")
    if (
        record.get("state") != "intervention"
        or identity.get("kind") != "cleanup"
        or identity.get("project_id") != project_id
        or not isinstance(task, str)
        or not _COMPONENT_RE.fullmatch(task)
        or not isinstance(target, str)
        or not target
        or identity.get("work_generation") != target
    ):
        return False
    root = shared_root / "operations" / "cleanup"
    for directory in (root / "active", root):
        try:
            with open_directory_nofollow(directory) as fd:
                operation = read_regular_json_limited_at(
                    fd, f"{task}.json", max_bytes=1_048_576, record_type="maintenance_cleanup"
                )
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, RecursionError):
            return False
        cleanup = operation.get("cleanup")
        return (
            isinstance(cleanup, Mapping)
            and cleanup.get("task_id") == task
            and cleanup.get("operation_id") == target
            and cleanup.get("state") == "completed"
        )
    return False


def _directory_stamp(fd: int) -> list[int]:
    meta = os.fstat(fd)
    return [meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns]


def _scan_maintenance_dir(
    directory: Path,
    shared_root: Path,
    *,
    default_project_id: str,
    retired_scan: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool, bool, int]:
    """Read one bounded page and recheck previously discovered interventions."""
    items: list[dict[str, Any]] = []
    skipped = 0
    retired = retired_scan is not None
    try:
        with open_directory_nofollow(directory) as dir_fd:
            stamp = _directory_stamp(dir_fd)
            offset = 0
            names: set[str] = set()
            # Keep moving through a changing directory, but only certify a
            # complete pass when the directory stayed stable throughout.
            partial_pass = False
            if retired_scan:
                saved = retired_scan.get("offset")
                known = retired_scan.get("names")
                if (
                    type(saved) is int
                    and 0 <= saved < 2**63
                    and isinstance(known, list)
                    and len(known) <= _MAINTENANCE_PROJECT_MAX_ITEMS
                    and all(
                        isinstance(n, str) and n.endswith(".json") and "/" not in n and "\x00" not in n for n in known
                    )
                ):
                    previous_stamp = retired_scan.get("stamp")
                    if previous_stamp == stamp:
                        offset = saved
                        partial_pass = bool(retired_scan.get("partial_pass"))
                    elif (
                        isinstance(previous_stamp, list)
                        and previous_stamp[:2] == stamp[:2]
                        and retired_scan.get("more")
                    ):
                        offset = saved
                        partial_pass = True
                    names.update(known)
            truncated = False
            with directory_stream(directory, offset) as next_entry:
                for _ in range(_MAINTENANCE_SCAN_LIMIT):
                    name, offset = next_entry()
                    if name is None:
                        break
                    if name.endswith(".json"):
                        names.add(name)
                else:
                    truncated = next_entry()[0] is not None
            keep = []
            for name in sorted(names):
                try:
                    record = read_regular_json_limited_at(
                        dir_fd,
                        name,
                        max_bytes=_MAINTENANCE_DESCRIPTOR_MAX_BYTES,
                        record_type="maintenance_descriptor",
                        display_path=directory / name,
                    )
                except (OSError, RuntimeError, TypeError, ValueError, KeyError, RecursionError):
                    skipped += 1
                    continue
                extracted = _extract_maintenance_item(
                    record,
                    default_project_id=default_project_id,
                    allowed_states={"intervention"} if retired else None,
                )
                if extracted is not None and not _completed_cleanup(record, shared_root, default_project_id):
                    items.append(extracted)
                    keep.append(name)
            if retired_scan is not None:
                limit = _MAINTENANCE_PROJECT_MAX_ITEMS
                partial_pass |= bool(skipped) or len(keep) > limit or _directory_stamp(dir_fd) != stamp
                # Recheck the highest-priority items on every page. A partial
                # pass retries from the beginning only after reaching EOF.
                ranked = sorted(zip(items, keep), key=lambda pair: _maintenance_sort_key(pair[0]))
                retry = partial_pass and not truncated
                retired_scan.clear()
                retired_scan.update(
                    stamp=stamp,
                    offset=0 if retry else offset,
                    more=truncated,
                    partial_pass=partial_pass and truncated,
                    names=[name for _, name in ranked[:limit]],
                )
                truncated |= partial_pass
    except FileNotFoundError:
        return [], False, False, 0
    except (OSError, RuntimeError, ValueError):
        return [], False, True, 0
    return items, truncated, False, skipped


def _maintenance_sort_key(item: Mapping[str, Any]) -> tuple[int, int, str, str, str, str]:
    state = str(item.get("state") or "")
    retries = item.get("retry_count")
    retry_int = retries if type(retries) is int and retries >= 0 else 0
    return (
        0 if state == "intervention" else (1 if state == "waiting" else 2),
        -retry_int,
        str(item.get("project_id") or ""),
        str(item.get("kind") or ""),
        str(item.get("target_id") or ""),
        str(item.get("work_generation") or ""),
    )


def _maintenance_dedup_key(item: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(item.get("project_id") or ""),
        str(item.get("kind") or ""),
        str(item.get("target_id") or ""),
        str(item.get("work_generation") or ""),
    )


def publish_project_maintenance_blockers_unavailable(
    runtime_root: Path,
    project_id: str,
    *,
    error_type: str | None = None,
) -> dict[str, Any]:
    """Record an unavailable snapshot locally when maintenance blocker publication fails."""
    snapshot: dict[str, Any] = {
        "schema_version": MAINTENANCE_BLOCKERS_SCHEMA_VERSION,
        "project_id": project_id,
        "observed_at": _utc_now(),
        "coverage": "unavailable",
        "truncated": False,
        "total": 0,
        "omitted_count": 0,
        "items": [],
    }
    safe_error = _safe_token(error_type)
    if safe_error is not None:
        snapshot["error"] = safe_error
    project_dir = machine_project_paths(Path(runtime_root), project_id)["root"]
    project_dir.mkdir(parents=True, exist_ok=True)
    atomic_replace(project_dir / MAINTENANCE_BLOCKERS_FILENAME, {"maintenance_blockers": snapshot})
    return snapshot


def _load_local_blocker_items(
    project_dir: Path,
    shared_root: Path,
    project_id: str,
    local_identity: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    from ..runtime.maintenance_service import read_local_eligibility_view

    entries, error_reason = read_local_eligibility_view(
        project_dir,
        shared_root,
        local_identity=dict(local_identity) if isinstance(local_identity, Mapping) else None,
    )
    items: list[dict[str, Any]] = []
    for entry in entries.values():
        if entry.get("scope") != "local_blocker":
            continue
        kind = _safe_token(entry.get("kind"))
        target_id = _safe_token(entry.get("target_id"))
        work_generation = _safe_token(entry.get("work_generation"))
        if kind is None or target_id is None or work_generation is None:
            continue
        reason = _safe_token(entry.get("reason")) or "local_blocker"
        item: dict[str, Any] = {
            "project_id": project_id,
            "kind": kind,
            "target_id": target_id,
            "work_generation": work_generation,
            "state": "waiting",
            "phase": _safe_token(entry.get("phase")),
            "retry_count": 0,
            "reason": reason,
            "failure_code": reason,
            "wait_scope": "local_blocker",
        }
        due_at = _safe_timestamp(entry.get("revisit_at"))
        if due_at is not None:
            item["due_at"] = due_at
        updated_at = _safe_timestamp(entry.get("updated_at"))
        if updated_at is not None:
            item["updated_at"] = updated_at
        items.append(item)
    return items, error_reason


def publish_project_maintenance_blockers(
    runtime_root: Path,
    project_id: str,
    shared_root: Path,
    *,
    progress: Mapping[str, Any] | None = None,
    local_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture bounded maintenance blockers in an isolated worker and publish machine-locally."""
    maint_root = Path(shared_root) / "operations" / "maintenance-v1"
    active_items, active_truncated, active_unavailable, active_skipped = _scan_maintenance_dir(
        maint_root / "active",
        shared_root,
        default_project_id=project_id,
    )
    project_dir = machine_project_paths(Path(runtime_root), project_id)["root"]
    try:
        previous = read_regular_json_limited(
            project_dir / MAINTENANCE_BLOCKERS_FILENAME,
            max_bytes=_MAINTENANCE_SNAPSHOT_MAX_BYTES,
            record_type="maintenance_blockers",
        )
        scan = previous.get("retired_scan")
    except (OSError, RuntimeError, TypeError, ValueError, RecursionError):
        scan = {}
    if not isinstance(scan, dict):
        scan = {}
    retired_items, retired_truncated, retired_unavailable, retired_skipped = _scan_maintenance_dir(
        maint_root / "retired",
        shared_root,
        default_project_id=project_id,
        retired_scan=scan,
    )
    by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for item in active_items:
        by_key[_maintenance_dedup_key(item)] = item
    for item in retired_items:
        key = _maintenance_dedup_key(item)
        existing = by_key.get(key)
        # Never allow an unversioned retired entry to overwrite a live active item;
        # versioned retired entries share the exact work_generation so terminal wins.
        if existing is not None and not item.get("work_generation"):
            continue
        by_key[key] = item
    if isinstance(progress, Mapping) and isinstance(progress.get("descriptor"), Mapping):
        extracted = _extract_maintenance_item(progress["descriptor"], default_project_id=project_id)
        if extracted is not None and not _completed_cleanup(progress["descriptor"], shared_root, project_id):
            by_key[_maintenance_dedup_key(extracted)] = extracted
    local_items, local_error = _load_local_blocker_items(
        project_dir, shared_root, project_id, local_identity=local_identity
    )
    for item in local_items:
        key = _maintenance_dedup_key(item)
        existing = by_key.get(key)
        if existing is not None and existing.get("state") == "intervention":
            continue
        by_key[key] = item
    matched = sorted(by_key.values(), key=_maintenance_sort_key)
    shown = matched[:_MAINTENANCE_PROJECT_MAX_ITEMS]
    truncated = active_truncated or retired_truncated or len(matched) > len(shown)
    if active_unavailable and retired_unavailable and not matched:
        coverage = "unavailable"
    elif (
        active_unavailable
        or retired_unavailable
        or local_error is not None
        or truncated
        or active_skipped > 0
        or retired_skipped > 0
    ):
        coverage = "partial"
    else:
        coverage = "complete"
    snapshot = {
        "schema_version": MAINTENANCE_BLOCKERS_SCHEMA_VERSION,
        "project_id": project_id,
        "observed_at": _utc_now(),
        "coverage": coverage,
        "truncated": truncated,
        "total": len(matched),
        "omitted_count": max(0, len(matched) - len(shown)),
        "items": shown,
    }
    project_dir.mkdir(parents=True, exist_ok=True)
    atomic_replace(
        project_dir / MAINTENANCE_BLOCKERS_FILENAME, {"maintenance_blockers": snapshot, "retired_scan": scan}
    )
    return snapshot


def read_machine_maintenance_blockers(
    runtime: Any,
    bindings: Sequence[Any],
    *,
    project_id: str | None = None,
    reason: str | None = None,
    limit: int = _MAINTENANCE_MAX_ITEMS,
    now: float | None = None,
    max_age_seconds: float = _MAINTENANCE_SNAPSHOT_MAX_AGE_SECONDS,
) -> dict[str, Any] | None:
    """Read-only machine-local inspection of published maintenance blocker snapshots."""
    matched: list[dict[str, Any]] = []
    seen_projects: set[str] = set()
    any_truncated = False
    any_partial = False
    any_unavailable = False
    any_readable = False
    any_stale = False
    missing_projects = 0
    latest_observed_at: str | None = None
    known_extra_omitted = 0

    for binding in bindings:
        binding_project_id = getattr(binding, "project_id", None)
        if not isinstance(binding_project_id, str) or not binding_project_id:
            continue
        if project_id is not None and binding_project_id != project_id:
            continue
        if binding_project_id in seen_projects:
            continue
        seen_projects.add(binding_project_id)
        project_dir = runtime.project_paths(binding_project_id)["root"]
        try:
            with open_directory_nofollow(project_dir) as dir_fd:
                meta = os.lstat(MAINTENANCE_BLOCKERS_FILENAME, dir_fd=dir_fd)
                if not stat.S_ISREG(meta.st_mode) or stat.S_ISLNK(meta.st_mode):
                    any_unavailable = True
                    continue
                envelope = read_regular_json_limited_at(
                    dir_fd,
                    MAINTENANCE_BLOCKERS_FILENAME,
                    max_bytes=_MAINTENANCE_SNAPSHOT_MAX_BYTES,
                    record_type="maintenance_blockers",
                    display_path=project_dir / MAINTENANCE_BLOCKERS_FILENAME,
                )
        except FileNotFoundError:
            missing_projects += 1
            continue
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, RecursionError):
            any_unavailable = True
            continue
        if not isinstance(envelope, Mapping):
            any_unavailable = True
            continue
        snapshot = envelope.get("maintenance_blockers")
        if not isinstance(snapshot, Mapping):
            any_unavailable = True
            continue
        if snapshot.get("schema_version") != MAINTENANCE_BLOCKERS_SCHEMA_VERSION:
            any_unavailable = True
            continue
        if snapshot.get("project_id") != binding_project_id:
            any_unavailable = True
            continue
        raw_items = snapshot.get("items")
        if not isinstance(raw_items, list):
            any_unavailable = True
            continue

        snap_observed_at = _safe_timestamp(snapshot.get("observed_at"))
        snap_is_recent = snap_observed_at is not None and _is_recent_timestamp(
            snap_observed_at, now=now, max_age_seconds=max_age_seconds
        )
        if snap_observed_at is not None and (latest_observed_at is None or snap_observed_at > latest_observed_at):
            latest_observed_at = snap_observed_at

        snap_truncated = snapshot.get("truncated") is True
        raw_coverage = snapshot.get("coverage")
        if isinstance(raw_coverage, str) and raw_coverage in {"complete", "partial", "unavailable"}:
            snap_coverage = raw_coverage
        else:
            if raw_coverage is not None:
                any_partial = True
            snap_coverage = "partial" if snap_truncated else "complete"

        if snap_coverage == "unavailable":
            any_unavailable = True
        else:
            any_readable = True
            if snap_coverage == "partial":
                any_partial = True
        if snap_truncated:
            any_truncated = True
        if not snap_is_recent:
            any_stale = True

        snap_retained_valid = 0
        for raw_item in raw_items[:_MAINTENANCE_PROJECT_MAX_ITEMS]:
            if not isinstance(raw_item, Mapping):
                any_partial = True
                continue
            item_project_id = _bounded_text(raw_item.get("project_id"), limit=256)
            kind = _bounded_text(raw_item.get("kind"), limit=64)
            target_id = _bounded_text(raw_item.get("target_id"), limit=160)
            state = _bounded_text(raw_item.get("state"), limit=32)
            retries = raw_item.get("retry_count")
            if (
                item_project_id is None
                or item_project_id != binding_project_id
                or kind is None
                or target_id is None
                or state is None
                or type(retries) is not int
                or retries < 0
            ):
                any_partial = True
                continue
            snap_retained_valid += 1
            if project_id is not None and item_project_id != project_id:
                continue
            failure_code = _bounded_text(raw_item.get("failure_code"), limit=96)
            if reason is not None and failure_code != reason:
                continue
            item_entry: dict[str, Any] = {
                "project_id": item_project_id,
                "kind": kind,
                "target_id": target_id,
                "state": state,
                "phase": _bounded_text(raw_item.get("phase"), limit=64),
                "retry_count": retries,
                "failure_code": failure_code,
                "failure_type": _bounded_text(raw_item.get("failure_type"), limit=64),
                "due_at": _safe_timestamp(raw_item.get("due_at")),
                "updated_at": _safe_timestamp(raw_item.get("updated_at")),
            }
            work_generation = _bounded_text(raw_item.get("work_generation"), limit=160)
            if work_generation is not None:
                item_entry["work_generation"] = work_generation
            matched.append(item_entry)

        raw_total = snapshot.get("total")
        raw_omitted = snapshot.get("omitted_count")
        snap_extra = 0
        if type(raw_total) is int and raw_total > snap_retained_valid:
            snap_extra = max(snap_extra, raw_total - snap_retained_valid)
        if type(raw_omitted) is int and raw_omitted > 0:
            snap_extra = max(snap_extra, raw_omitted)
        if snap_extra > 0:
            any_truncated = True
            any_partial = True
            if reason is None:
                known_extra_omitted += snap_extra

    has_missing_gap = missing_projects > 0 and (any_readable or any_unavailable)
    if any_unavailable and not any_readable and not matched:
        coverage = "unavailable"
    elif any_unavailable or any_partial or any_truncated or has_missing_gap:
        coverage = "partial"
    else:
        coverage = "complete"
    freshness = "stale" if any_stale else "fresh"

    if not matched and coverage == "complete" and not any_truncated:
        return None
    # Healthy idle projects with only clean empty snapshots + uninitialized peers shouldn't alarm
    # unless a blocker matched, a snapshot was truncated/unavailable/partial, or an empty snapshot was stale.
    if not matched and not any_unavailable and not any_partial and not any_truncated and not any_stale:
        return None

    matched.sort(key=_maintenance_sort_key)
    cap = max(1, min(limit, _MAINTENANCE_MAX_ITEMS))
    shown = matched[:cap]
    total = len(matched) + known_extra_omitted
    omitted_count = max(0, len(matched) - len(shown)) + known_extra_omitted
    return {
        "observed_at": latest_observed_at,
        "freshness": freshness,
        "coverage": coverage,
        "truncated": any_truncated or omitted_count > 0,
        "total": total,
        "omitted_count": omitted_count,
        "items": shown,
    }


def inspect_idle_job_blocker(
    runtime: Any,
    *,
    runtime_id: str | None = None,
    project_id: str | None = None,
    agent_verified: bool = False,
    agent_instance_id: str | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Read-only machine-local inspection of active Idle Job blockers or recent resets."""
    try:
        from .idle_job_status import observe_idle_job_status

        observed = observe_idle_job_status(
            runtime,
            runtime_id=runtime_id,
            agent_verified=agent_verified,
            agent_instance_id=agent_instance_id,
            now=now,
        )
    except Exception:
        return None
    if not isinstance(observed, Mapping):
        return None
    state = _bounded_text(observed.get("state"), limit=64)
    reason = _bounded_text(observed.get("reason"), limit=128)
    if state is None or reason is None or state == "disabled":
        return None
    demand_detail = observed.get("demand_detail") if isinstance(observed.get("demand_detail"), Mapping) else None
    interval_detail = observed.get("interval_detail") if isinstance(observed.get("interval_detail"), Mapping) else None
    raw_reset = interval_detail.get("last_reset") if isinstance(interval_detail, Mapping) else None
    last_reset = dict(raw_reset) if isinstance(raw_reset, Mapping) else None
    blocking_project_ids: list[str] = []
    project_count: int | None = None
    demand_code: str | None = None
    demand_reason: str | None = None
    demand_live: bool | None = None
    if demand_detail is not None:
        demand_code = _bounded_text(demand_detail.get("code"), limit=128)
        demand_reason = _bounded_text(demand_detail.get("reason"), limit=128)
        if type(demand_detail.get("live")) is bool:
            demand_live = demand_detail["live"]
        raw_count = demand_detail.get("project_count")
        if type(raw_count) is int and raw_count >= 0:
            project_count = raw_count
        raw_projects = demand_detail.get("projects")
        if isinstance(raw_projects, list):
            for entry in raw_projects[:3]:
                if isinstance(entry, Mapping):
                    pid = _bounded_text(entry.get("project_id"), limit=256)
                    if pid is not None and pid not in blocking_project_ids:
                        blocking_project_ids.append(pid)
    is_active_blocker = state in {"blocked", "backoff"} or (
        state in {"waiting", "stopping"} and reason == "unknown_demand" and demand_live is True
    )
    is_recent_reset = (
        agent_verified
        and last_reset is not None
        and _is_recent_timestamp(last_reset.get("reset_at"), now=now, max_age_seconds=_MAX_RECENT_RESET_SECONDS)
    )
    if not is_active_blocker and not is_recent_reset:
        return None
    if project_id is not None and project_id not in blocking_project_ids:
        return None
    return {
        "state": state,
        "reason": reason,
        "demand_code": demand_code,
        "demand_reason": demand_reason,
        "demand_live": demand_live,
        "blocking_project_ids": blocking_project_ids,
        "project_count": project_count,
        "last_reset": last_reset if is_recent_reset else None,
    }


__all__ = [
    "DEFAULT_LOG_MAX_BYTES",
    "MIN_LOG_MAX_BYTES",
    "MAX_LOG_MAX_BYTES",
    "MAINTENANCE_BLOCKERS_FILENAME",
    "MAINTENANCE_BLOCKERS_SCHEMA_VERSION",
    "PreparedAgentDiagnostics",
    "prepare_agent_diagnostics",
    "update_diagnostic_evidence",
    "read_diagnostic_record",
    "reconcile_agent_diagnostics",
    "diagnostics_status",
    "summarize_diagnostic_record",
    "publish_project_maintenance_blockers",
    "publish_project_maintenance_blockers_unavailable",
    "read_machine_maintenance_blockers",
    "inspect_idle_job_blocker",
    "AgentLogService",
    "bounded_exception_evidence",
    "parse_log_size",
    "format_log_size",
]
