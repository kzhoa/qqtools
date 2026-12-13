"""Bounded, strictly zero-side-effect observation engine for `qexp queue`."""

from __future__ import annotations

import json
import math
import os
import shlex
import stat
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..agent.external_vram import order_free_gpus_by_external_vram
from ..agent.identity import _effective_runtime_id
from ..agent.idle_job_status import observe_idle_job_status
from ..config_types import RootConfig
from ..infrastructure.filesystem import read_regular_bytes_limited, read_regular_bytes_limited_at
from ..runtime.dependencies import DependencyGate
from ..runtime.group_namespace import (
    GroupNotPublished,
    GroupPublicationUnavailable,
    GroupRecordNotFound,
    group_directory,
    read_group,
)
from ..runtime.operation_store import operation_exists
from ..runtime.paths import local_paths, shared_paths, task_path
from ..runtime.placement import task_machine_matches
from ..runtime.project_format import RANKED_QUEUE_ACTIVATING_FENCE, RANKED_QUEUE_CAPABILITY, schema_version_path
from ..runtime.project_format import project_id as compute_project_id
from ..runtime.ready.index import classify_ready_marker
from ..runtime.ready.traversal import ReadyCursor, _cursor_path, _default_cursor, load_ready_cursor, peek_ready_marker
from ..runtime.records import TaskRecord, normalize_group_record, utc_now, validate_identifier
from ..runtime.store import JSONRecordSizeError
from ..runtime.submission_control import SubmissionControlUnavailable, read_submission_state
from ..runtime.work_budget import SliceBudget, WorkBudgetPolicy

SCHEMA_VERSION = 1
SUPPORTED_SCHEDULING_MODEL = "cursor_v1"

DEFAULT_MAX_MACHINES = 32
DEFAULT_MAX_CANDIDATES_PER_ROUTE = 32
DEFAULT_MAX_FILE_READS = 256
DEFAULT_MAX_TASK_HYDRATIONS = 128
DEFAULT_MAX_TOTAL_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_WALL_BUDGET_MS = 1500
_DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 10.0


class QueueBudgetExhausted(Exception):
    """Raised internally when a shared QueueObservationBudget limit is reached."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"queue observation budget exhausted: {reason}")
        self.reason = reason


class QueueFilterError(ValueError):
    """Raised when `--worker` or `--group` does not match the selected Project."""

    def __init__(self, message: str, *, code: str, available: list[str]) -> None:
        super().__init__(message)
        self.code = code
        self.available = available


@dataclass
class QueueObservationBudget:
    """Shared bounded-I/O budget and snapshot-scoped read cache for one queue view."""

    max_machines: int = DEFAULT_MAX_MACHINES
    max_candidates_per_route: int = DEFAULT_MAX_CANDIDATES_PER_ROUTE
    max_file_reads: int = DEFAULT_MAX_FILE_READS
    max_task_hydrations: int = DEFAULT_MAX_TASK_HYDRATIONS
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES
    wall_budget_ms: int = DEFAULT_WALL_BUDGET_MS
    monotonic: Callable[[], float] = time.monotonic

    file_reads_consumed: int = 0
    task_hydrations_consumed: int = 0
    bytes_consumed: int = 0
    exhausted_reason: str | None = None
    has_more_machines: bool = False
    _start_monotonic: float = field(init=False)
    _json_cache: dict[Path, dict[str, Any]] = field(default_factory=dict, init=False)
    _missing_cache: set[Path] = field(default_factory=set, init=False)
    _task_cache: dict[str, TaskRecord | None] = field(default_factory=dict, init=False)
    _group_cache: dict[str, dict[str, Any] | Exception] = field(default_factory=dict, init=False)
    _submission_cache: dict[str, str | Exception] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._start_monotonic = self.monotonic()

    @property
    def elapsed_ms(self) -> int:
        return max(0, int((self.monotonic() - self._start_monotonic) * 1000))

    def mark_exhausted(self, reason: str) -> None:
        if self.exhausted_reason is None:
            self.exhausted_reason = reason

    def check_wall_time(self) -> None:
        if self.elapsed_ms >= self.wall_budget_ms:
            self.mark_exhausted("wall_time")
            raise QueueBudgetExhausted("wall_time")

    def read_json_cached(
        self,
        path: Path,
        *,
        max_single_bytes: int | None = None,
        record_type: str = "record",
    ) -> dict[str, Any]:
        """Read and parse one JSON object with pre-parse byte cap and snapshot caching."""
        if path in self._json_cache:
            return self._json_cache[path]
        if path in self._missing_cache:
            raise FileNotFoundError(path)
        self.check_wall_time()
        if self.file_reads_consumed >= self.max_file_reads:
            self.mark_exhausted("file_reads")
            raise QueueBudgetExhausted("file_reads")
        remaining_bytes = self.max_total_bytes - self.bytes_consumed
        if remaining_bytes <= 0:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        byte_limit = remaining_bytes if max_single_bytes is None else min(remaining_bytes, max_single_bytes)
        self.file_reads_consumed += 1
        try:
            raw = read_regular_bytes_limited(path, max_bytes=byte_limit, record_type=record_type)
        except FileNotFoundError:
            self._missing_cache.add(path)
            raise
        except JSONRecordSizeError as exc:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes") from exc
        except (RuntimeError, ValueError) as exc:
            msg = str(exc).lower()
            if "bounded regular file" in msg or "exceeds" in msg or "size" in msg:
                self.mark_exhausted("bytes")
                raise QueueBudgetExhausted("bytes") from exc
            raise
        self.bytes_consumed += len(raw)
        if self.bytes_consumed > self.max_total_bytes:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"{record_type} at {path} must be a JSON object.")
        self._json_cache[path] = parsed
        return parsed

    def hydrate_task(self, shared_root: Path, task_id: str) -> TaskRecord | None:
        """Read and cache one TaskRecord under the shared hydration budget."""
        if task_id in self._task_cache:
            return self._task_cache[task_id]
        self.check_wall_time()
        if self.task_hydrations_consumed >= self.max_task_hydrations:
            self.mark_exhausted("task_hydrations")
            raise QueueBudgetExhausted("task_hydrations")
        self.task_hydrations_consumed += 1
        path = task_path(shared_root, task_id)
        try:
            record = TaskRecord.from_dict(self.read_json_cached(path, record_type="Task"))
        except (FileNotFoundError, KeyError, OSError, TypeError, ValueError):
            self._task_cache[task_id] = None
            return None
        self._task_cache[task_id] = record
        return record

    def read_bytes_budgeted(
        self,
        path: Path,
        max_single_bytes: int,
        *,
        record_type: str = "record",
    ) -> bytes:
        """Read bounded regular-file bytes under the shared read, byte, and wall budgets."""
        self.check_wall_time()
        if self.file_reads_consumed >= self.max_file_reads:
            self.mark_exhausted("file_reads")
            raise QueueBudgetExhausted("file_reads")
        remaining_bytes = self.max_total_bytes - self.bytes_consumed
        if remaining_bytes <= 0:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        byte_limit = min(remaining_bytes, max_single_bytes)
        self.file_reads_consumed += 1
        try:
            raw = read_regular_bytes_limited(path, max_bytes=byte_limit, record_type=record_type)
        except FileNotFoundError:
            self._missing_cache.add(path)
            raise
        except JSONRecordSizeError as exc:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes") from exc
        except (RuntimeError, ValueError) as exc:
            msg = str(exc).lower()
            if "bounded regular file" in msg or "exceeds" in msg or "size" in msg:
                # Distinguish structural record limit breach from cumulative budget exhaustion.
                try:
                    actual_size = path.lstat().st_size
                except OSError:
                    actual_size = max_single_bytes + 1
                if actual_size <= max_single_bytes:
                    self.mark_exhausted("bytes")
                    raise QueueBudgetExhausted("bytes") from exc
                raise ValueError(f"{record_type} exceeds its {max_single_bytes}-byte limit: {path}") from exc
            raise
        self.bytes_consumed += len(raw)
        if self.bytes_consumed > self.max_total_bytes:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        return raw

    def read_json_at(
        self,
        dir_fd: int,
        name: str,
        *,
        max_bytes: int,
        record_type: str,
        display_path: Path | None = None,
    ) -> dict[str, Any]:
        """Descriptor-relative bounded JSON read enforced against the shared budget."""
        label = display_path if display_path is not None else name
        self.check_wall_time()
        if self.file_reads_consumed >= self.max_file_reads:
            self.mark_exhausted("file_reads")
            raise QueueBudgetExhausted("file_reads")
        remaining_bytes = self.max_total_bytes - self.bytes_consumed
        if remaining_bytes <= 0:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        byte_limit = min(remaining_bytes, max_bytes)
        self.file_reads_consumed += 1
        try:
            raw = read_regular_bytes_limited_at(
                dir_fd,
                name,
                max_bytes=byte_limit,
                record_type=record_type,
                display_path=display_path,
            )
        except FileNotFoundError:
            raise
        except JSONRecordSizeError as exc:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes") from exc
        except (RuntimeError, ValueError) as exc:
            msg = str(exc).lower()
            if "bounded regular file" in msg or "exceeds" in msg or "size" in msg:
                try:
                    actual_size = os.lstat(name, dir_fd=dir_fd).st_size
                except OSError:
                    actual_size = max_bytes + 1
                if actual_size <= max_bytes:
                    self.mark_exhausted("bytes")
                    raise QueueBudgetExhausted("bytes") from exc
                raise ValueError(f"{record_type} exceeds its {max_bytes}-byte limit: {label}") from exc
            raise
        self.bytes_consumed += len(raw)
        if self.bytes_consumed > self.max_total_bytes:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"{record_type} at {label} must be a JSON object.")
        return parsed

    def read_system_bytes_budgeted(
        self,
        path: Path,
        max_single_bytes: int,
        *,
        record_type: str = "system_record",
    ) -> bytes:
        """Read bounded system/host bytes (e.g. /etc/machine-id, /proc/.../boot_id) under budget."""
        self.check_wall_time()
        if self.file_reads_consumed >= self.max_file_reads:
            self.mark_exhausted("file_reads")
            raise QueueBudgetExhausted("file_reads")
        remaining_bytes = self.max_total_bytes - self.bytes_consumed
        if remaining_bytes <= 0:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        byte_limit = min(remaining_bytes, max_single_bytes)
        self.file_reads_consumed += 1
        with path.open("rb") as handle:
            raw = handle.read(byte_limit + 1)
        self.bytes_consumed += len(raw)
        if self.bytes_consumed > self.max_total_bytes:
            self.mark_exhausted("bytes")
            raise QueueBudgetExhausted("bytes")
        if len(raw) > byte_limit:
            if byte_limit < max_single_bytes:
                self.mark_exhausted("bytes")
                raise QueueBudgetExhausted("bytes")
            raise ValueError(f"{record_type} exceeds its {max_single_bytes}-byte limit: {path}")
        return raw

    def read_json_limited(self, path: Path, *, max_bytes: int, record_type: str = "record") -> dict[str, Any]:
        """Storage-compatible adapter so group_namespace authority checks share this budget."""
        return self.read_json_cached(path, max_single_bytes=max_bytes, record_type=record_type)

    def read_submission_state_cached(self, cfg: object, operation_id: str) -> str:
        """Read one Submission state without repair and with snapshot caching."""
        if operation_id in self._submission_cache:
            cached = self._submission_cache[operation_id]
            if isinstance(cached, Exception):
                raise cached
            return cached
        self.check_wall_time()
        try:
            value = read_submission_state(
                cfg,  # type: ignore[arg-type]
                operation_id,
                should_request_repair=False,
                read_json_fn=self.read_json_cached,
                read_bytes_fn=self.read_bytes_budgeted,
            )
        except QueueBudgetExhausted:
            raise
        except Exception as exc:
            self._submission_cache[operation_id] = exc
            raise
        self._submission_cache[operation_id] = value
        return value

    def read_group_cached(self, shared_root: Path, group_name: str) -> dict[str, Any]:
        """Read one Group without repair and with snapshot caching."""
        if group_name in self._group_cache:
            cached = self._group_cache[group_name]
            if isinstance(cached, Exception):
                raise cached
            return cached
        self.check_wall_time()
        try:
            value = normalize_group_record(
                read_group(
                    shared_root,
                    group_name,
                    should_request_repair=False,
                    storage=self,
                    read_json_fn=self.read_json_cached,
                    read_submission_state_fn=self.read_submission_state_cached,
                )
            )
        except QueueBudgetExhausted:
            raise
        except Exception as exc:
            self._group_cache[group_name] = exc
            raise
        self._group_cache[group_name] = value
        return value

    def dependency_gate_cached(self, cfg: RootConfig, task: TaskRecord) -> DependencyGate:
        """Evaluate direct prerequisite Task truth using the shared cache and budget."""
        if not task.depends_on_task_ids:
            return DependencyGate("ready")
        invalid: list[dict[str, str]] = []
        blocked: list[dict[str, str]] = []
        waiting: list[dict[str, str]] = []
        for dep_id in task.depends_on_task_ids:
            try:
                dependency = self.hydrate_task(cfg.shared_root, dep_id)
            except QueueBudgetExhausted:
                return DependencyGate("pending", ({"task_id": dep_id, "reason": "budget_exhausted"},))
            if dependency is None:
                invalid.append({"task_id": dep_id, "reason": "missing_or_invalid"})
                continue
            if (
                dependency.control.get("cleanup_operation_id")
                or dependency.control.get("cleanup_state")
                or operation_exists(cfg, "cleanup", dep_id)
            ):
                invalid.append({"task_id": dep_id, "reason": "cleanup_in_progress"})
                continue
            projection = dependency.state.get("projection")
            if projection in {"failed", "cancelled"}:
                blocked.append({"task_id": dep_id, "reason": str(projection)})
            elif projection != "succeeded":
                waiting.append({"task_id": dep_id, "reason": str(projection or "unknown")})
        if invalid:
            return DependencyGate("invalid", tuple(invalid))
        if blocked:
            return DependencyGate("blocked", tuple(blocked))
        if waiting:
            return DependencyGate("waiting", tuple(waiting))
        return DependencyGate("ready")

    def to_dict(self) -> dict[str, Any]:
        return {
            "file_reads_consumed": self.file_reads_consumed,
            "task_hydrations_consumed": self.task_hydrations_consumed,
            "bytes_consumed": self.bytes_consumed,
            "elapsed_ms": self.elapsed_ms,
            "exhausted_reason": self.exhausted_reason,
            "has_more_machines": self.has_more_machines,
        }


def _parse_iso_utc(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _detect_scheduling_model(cfg: RootConfig, budget: QueueObservationBudget) -> tuple[str, list[str]]:
    """Select the projection engine strictly from the Project's activated protocol."""
    model = SUPPORTED_SCHEDULING_MODEL
    active_features: list[str] = []
    try:
        schema_doc = budget.read_json_cached(schema_version_path(cfg), max_single_bytes=65536, record_type="schema")
        schema = schema_doc.get("schema")
        if isinstance(schema, Mapping):
            declared = schema.get("scheduling_model")
            if isinstance(declared, str) and declared:
                model = declared
            features = schema.get("active_features")
            if isinstance(features, list) and all(isinstance(item, str) for item in features):
                active_features = list(features)
            caps = schema.get("required_capabilities")
            if isinstance(caps, list) and all(isinstance(item, str) for item in caps):
                if RANKED_QUEUE_ACTIVATING_FENCE in caps and not (isinstance(declared, str) and declared):
                    model = RANKED_QUEUE_ACTIVATING_FENCE
                    if not active_features:
                        active_features = [RANKED_QUEUE_ACTIVATING_FENCE]
                elif RANKED_QUEUE_CAPABILITY in caps and not (isinstance(declared, str) and declared):
                    model = "ranked_queue_v1"
                    if not active_features:
                        active_features = [RANKED_QUEUE_CAPABILITY]
    except (FileNotFoundError, OSError, TypeError, ValueError, QueueBudgetExhausted):
        pass
    scheduling_path = cfg.shared_root / "project" / "scheduling.json"
    try:
        sched_doc = budget.read_json_cached(scheduling_path, max_single_bytes=65536, record_type="scheduling")
        sched = sched_doc.get("scheduling") if isinstance(sched_doc.get("scheduling"), Mapping) else sched_doc
        if isinstance(sched, Mapping):
            declared = sched.get("scheduling_model") or sched.get("model")
            if isinstance(declared, str) and declared:
                model = declared
            features = sched.get("active_features")
            if isinstance(features, list) and all(isinstance(item, str) for item in features):
                active_features = list(features)
    except (FileNotFoundError, OSError, TypeError, ValueError, QueueBudgetExhausted):
        pass
    return model, active_features


def _discover_machines(
    shared_root: Path,
    budget: QueueObservationBudget,
    *,
    worker_filter: str | None = None,
) -> tuple[list[str], list[str]]:
    """Bounded scan of registered machines in `.qexp/machines/`."""
    budget.check_wall_time()
    machines_dir = shared_paths(shared_root)["machines"]
    if not machines_dir.exists():
        if worker_filter is not None:
            raise QueueFilterError(
                f"Unknown worker {worker_filter!r}; no registered workers found in this Project.",
                code="unknown_worker",
                available=[],
            )
        return [], []
    if not machines_dir.is_dir():
        raise OSError(f"Project machines path is not a directory: {machines_dir}")

    # Direct O(1) lookup when --worker is explicitly specified (rejecting symlinks & invalid names).
    if worker_filter is not None:
        is_valid_name = True
        try:
            validate_identifier(worker_filter, "worker")
        except ValueError:
            is_valid_name = False
        if is_valid_name:
            target_dir = machines_dir / worker_filter
            target_record = target_dir / "machine.json"
            try:
                dir_meta = target_dir.lstat()
                rec_meta = target_record.lstat()
            except (FileNotFoundError, NotADirectoryError):
                dir_meta = None
                rec_meta = None
            if (
                dir_meta is not None
                and stat.S_ISDIR(dir_meta.st_mode)
                and rec_meta is not None
                and stat.S_ISREG(rec_meta.st_mode)
            ):
                return [worker_filter], [worker_filter]
        # Only scan boundedly to list registered workers in the error message.
        available: list[str] = []
        with os.scandir(machines_dir) as entries:
            for entry in entries:
                budget.check_wall_time()
                if entry.is_dir(follow_symlinks=False):
                    try:
                        rec_stat = (machines_dir / entry.name / "machine.json").lstat()
                    except (FileNotFoundError, NotADirectoryError):
                        continue
                    if stat.S_ISREG(rec_stat.st_mode):
                        available.append(entry.name)
                        if len(available) >= budget.max_machines:
                            break
        available.sort()
        raise QueueFilterError(
            _format_unknown_worker_error(worker_filter, available),
            code="unknown_worker",
            available=available,
        )

    # Bounded directory enumeration with cooperative wall-clock checks; propagate OSError.
    max_scan_entries = max(256, budget.max_machines * 8)
    discovered: list[str] = []
    scanned = 0
    with os.scandir(machines_dir) as entries:
        for entry in entries:
            scanned += 1
            if scanned % 16 == 0:
                budget.check_wall_time()
            if scanned > max_scan_entries:
                budget.has_more_machines = True
                break
            if entry.is_dir(follow_symlinks=False) and (machines_dir / entry.name / "machine.json").is_file():
                discovered.append(entry.name)
    discovered.sort()
    if len(discovered) > budget.max_machines:
        budget.has_more_machines = True
        return discovered[: budget.max_machines], discovered[: budget.max_machines]
    return discovered, discovered


def _format_unknown_worker_error(worker: str, available: list[str]) -> str:
    if not available:
        return f"Unknown worker {worker!r}; no registered workers found in this Project."
    joined = ", ".join(available)
    return f"Unknown worker {worker!r}. Registered workers: {joined}."


def _validate_group_filter(shared_root: Path, group_name: str, budget: QueueObservationBudget) -> None:
    """Verify `--group NAME` exists in the Project, or raise QueueFilterError."""
    try:
        budget.read_group_cached(shared_root, group_name)
        return
    except QueueBudgetExhausted:
        raise
    except (FileNotFoundError, GroupRecordNotFound, GroupNotPublished):
        pass
    except (GroupPublicationUnavailable, RuntimeError, OSError, ValueError):
        return
    available: list[str] = []
    try:
        gdir = group_directory(shared_root, storage=budget)
        if gdir.is_dir():
            raw_names: list[str] = []
            with os.scandir(gdir) as entries:
                for entry in entries:
                    if entry.is_file(follow_symlinks=False) and entry.name.endswith(".json"):
                        raw_names.append(entry.name[:-5])
            for candidate in sorted(raw_names):
                if len(available) >= 16:
                    break
                try:
                    budget.read_group_cached(shared_root, candidate)
                    available.append(candidate)
                except QueueBudgetExhausted:
                    break
                except (
                    FileNotFoundError,
                    GroupRecordNotFound,
                    GroupNotPublished,
                    GroupPublicationUnavailable,
                    OSError,
                    ValueError,
                ):
                    continue
    except (OSError, RuntimeError):
        available = []
    if not available:
        raise QueueFilterError(
            f"Unknown group {group_name!r}; this Project has no Groups.",
            code="unknown_group",
            available=[],
        )
    raise QueueFilterError(
        f"Unknown group {group_name!r}. Available groups: {', '.join(available)}.",
        code="unknown_group",
        available=available,
    )


def _read_local_cpu_lane(
    runtime_root: Path | None,
    budget: QueueObservationBudget,
    now_dt: datetime,
) -> dict[str, Any]:
    """Lock-free, zero-write read of local CPU lane policy and reservations."""
    unobservable = {"observable": False, "capacity_slots": None, "reserved_slots": None}
    if runtime_root is None or not runtime_root.is_dir():
        return unobservable
    paths = local_paths(runtime_root)
    policy_path = paths["cpu_policy"]
    capacity = 0
    try:
        policy_doc = budget.read_json_cached(policy_path, max_single_bytes=65536, record_type="cpu_policy")
        lane = policy_doc.get("cpu_lane")
        if not isinstance(lane, Mapping) or type(lane.get("capacity")) is not int or lane["capacity"] < 0:
            return unobservable
        capacity = lane["capacity"]
    except FileNotFoundError:
        # Compute default CPU policy purely in-memory without writing cpu_policy.json.
        capacity = 0
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        return unobservable

    reserved_slots = 0
    for key, check_expiry in (("cpu_active", False), ("cpu_provisional", True)):
        directory = paths[key]
        if not directory.is_dir():
            continue
        try:
            with os.scandir(directory) as entries:
                file_paths = sorted(
                    Path(entry.path)
                    for entry in entries
                    if entry.is_file(follow_symlinks=False) and entry.name.endswith(".json")
                )
        except OSError:
            continue
        for file_path in file_paths:
            try:
                doc = budget.read_json_cached(file_path, max_single_bytes=65536, record_type="cpu_reservation")
            except QueueBudgetExhausted:
                raise
            except (FileNotFoundError, OSError, TypeError, ValueError):
                continue
            reservation = doc.get("reservation")
            if not isinstance(reservation, Mapping):
                continue
            if check_expiry and _cpu_provisional_expired(reservation, now_dt):
                continue
            slots = reservation.get("cpu_slots", 0)
            if type(slots) is int and slots > 0:
                reserved_slots += slots
    return {
        "observable": True,
        "capacity_slots": capacity,
        "reserved_slots": reserved_slots,
    }


def _cpu_provisional_expired(reservation: Mapping[str, Any], now_dt: datetime) -> bool:
    if reservation.get("state") == "provisional" and "executor_owner" in reservation:
        return False
    expires_dt = _parse_iso_utc(reservation.get("expires_at"))
    return expires_dt is not None and expires_dt <= now_dt


def _read_local_idle_job(
    runtime_root: Path | None,
    budget: QueueObservationBudget,
    *,
    agent_fresh: bool,
) -> dict[str, Any]:
    """Read local Idle Job status preserving full production validation under the shared budget."""
    unobservable = {"observable": False, "state": None, "training_admission_impact": None}
    if runtime_root is None or not runtime_root.is_dir():
        return unobservable
    identity_path = runtime_root / "identity.json"
    if not identity_path.is_file():
        return unobservable
    idle_dir = runtime_root / "idle-job"
    if not idle_dir.is_dir():
        return unobservable
    # Read runtime identity through the shared budget so observe_idle_job_status does not bypass it.
    resolved_runtime_id: str | None = None
    try:
        raw_id = budget.read_json_cached(identity_path, max_single_bytes=65536, record_type="machine_identity")
        mr = raw_id.get("machine_runtime")
        if isinstance(mr, Mapping):
            effective = mr.get("runtime_id")
            seed = mr.get("instance_id")
            if isinstance(effective, str) and effective:
                resolved_runtime_id = effective
            elif isinstance(seed, str) and seed:
                resolved_runtime_id = _effective_runtime_id(
                    seed,
                    effective,
                    read_bytes_fn=lambda p, limit: budget.read_system_bytes_budgeted(
                        p, limit, record_type="host_machine_id"
                    ),
                )
    except QueueBudgetExhausted:
        raise
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError):
        resolved_runtime_id = "machine-runtime"
    try:
        status = observe_idle_job_status(
            runtime_root,
            runtime_id=resolved_runtime_id or "machine-runtime",
            agent_verified=agent_fresh,
            read_budget=budget,
        )
    except QueueBudgetExhausted:
        raise
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return unobservable
    if not isinstance(status, Mapping):
        return unobservable
    state = status.get("state")
    if not isinstance(state, str):
        return unobservable
    impact = "may_block" if state in {"running", "stopping", "blocked"} else "none"
    return {
        "observable": True,
        "state": state,
        "training_admission_impact": impact,
    }


def _resolve_local_machine_binding_budgeted(
    runtime_root: Path | None,
    cfg: RootConfig,
    proj_id: str,
    budget: QueueObservationBudget,
) -> str | None:
    """Resolve the bound local machine name for ``cfg`` under the shared observation budget."""
    if runtime_root is None or not runtime_root.is_dir():
        return None
    registry_path = runtime_root / "registry.json"
    if not registry_path.is_file():
        return None
    target_shared_root = str(cfg.shared_root)
    try:
        raw = budget.read_json_cached(registry_path, max_single_bytes=262144, record_type="machine_registry")
    except QueueBudgetExhausted:
        raise
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return None
    registry = raw.get("registry") if isinstance(raw, Mapping) else None
    bindings = registry.get("bindings") if isinstance(registry, Mapping) else None
    if not isinstance(bindings, list):
        return None
    for binding in bindings:
        if not isinstance(binding, Mapping):
            continue
        if (
            binding.get("project_id") == proj_id
            and binding.get("shared_root") == target_shared_root
            and isinstance(binding.get("machine_name"), str)
            and binding["machine_name"]
        ):
            return binding["machine_name"]
    return None


def _freshness_for_timestamp(
    timestamp_raw: object,
    interval_seconds: float,
    now_dt: datetime,
) -> tuple[str, int | None]:
    ts = _parse_iso_utc(timestamp_raw)
    if ts is None:
        return "unavailable", None
    elapsed = (now_dt - ts).total_seconds()
    age_seconds = max(0, int(round(elapsed)))
    if elapsed > interval_seconds * 3.0:
        return "stale", age_seconds
    return "fresh", age_seconds


def _observe_machine_state(
    shared_root: Path,
    machine_name: str,
    *,
    is_local: bool,
    runtime_root: Path | None,
    budget: QueueObservationBudget,
    now_dt: datetime,
) -> tuple[dict[str, Any], dict[str, int], bool]:
    """Observe one Machine's snapshots and GPU/CPU slot states.

    Returns ``(machine_dict, group_gpu_usage_on_machine, group_gpu_usage_known)``.
    """
    state_dir = shared_paths(shared_root)["machines"] / machine_name / "state"
    warnings: list[str] = []

    agent_doc: dict[str, Any] | None = None
    agent_missing = False
    agent_unreadable = False
    try:
        agent_doc = budget.read_json_cached(state_dir / "agent.json", max_single_bytes=131072, record_type="agent")
    except FileNotFoundError:
        agent_missing = True
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        agent_unreadable = True

    gpu_doc: dict[str, Any] | None = None
    gpu_missing = False
    gpu_unreadable = False
    try:
        gpu_doc = budget.read_json_cached(state_dir / "gpu.json", max_single_bytes=131072, record_type="gpu")
    except FileNotFoundError:
        gpu_missing = True
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        gpu_unreadable = True

    summary_doc: dict[str, Any] | None = None
    try:
        summary_doc = budget.read_json_cached(
            state_dir / "summary.json", max_single_bytes=262144, record_type="summary"
        )
    except FileNotFoundError:
        summary_doc = None
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        summary_doc = None

    agent = (
        agent_doc.get("agent")
        if isinstance(agent_doc, Mapping) and isinstance(agent_doc.get("agent"), Mapping)
        else None
    )
    gpu = gpu_doc.get("gpu") if isinstance(gpu_doc, Mapping) and isinstance(gpu_doc.get("gpu"), Mapping) else None
    summary = (
        summary_doc.get("summary")
        if isinstance(summary_doc, Mapping) and isinstance(summary_doc.get("summary"), Mapping)
        else None
    )

    interval = _DEFAULT_HEARTBEAT_INTERVAL_SECONDS
    if agent is not None:
        raw_interval = agent.get("heartbeat_interval_seconds")
        if (
            isinstance(raw_interval, (int, float))
            and not isinstance(raw_interval, bool)
            and math.isfinite(raw_interval)
            and raw_interval > 0
        ):
            interval = float(raw_interval)

    agent_state = str(agent.get("observed_state")) if agent is not None and agent.get("observed_state") else "unknown"
    age_seconds: int | None = None
    observed_at_str: str | None = None
    if agent_unreadable or (not agent_missing and agent is None):
        freshness = "unavailable"
    elif agent_missing:
        freshness = "missing"
    elif agent_state == "stopped":
        freshness = "stopped"
        observed_at_str = agent.get("heartbeat_at") if isinstance(agent.get("heartbeat_at"), str) else None
        _, age_seconds = _freshness_for_timestamp(observed_at_str, interval, now_dt)
    else:
        assert agent is not None
        observed_at_str = agent.get("heartbeat_at") if isinstance(agent.get("heartbeat_at"), str) else None
        freshness, age_seconds = _freshness_for_timestamp(observed_at_str, interval, now_dt)

    # Resource evidence freshness: machine_state.py only rewrites gpu.json/summary.json
    # when non-timestamp fields change (max_refresh_interval_seconds=None), while agent.json
    # refreshes on the heartbeat cadence. Therefore a fresh agent heartbeat certifies unchanged
    # gpu.json occupancy unless gpu.json is missing, unreadable, or on a mismatched generation.
    gpu_observed_at = gpu.get("observed_at") if gpu is not None and isinstance(gpu.get("observed_at"), str) else None
    if observed_at_str is None and gpu_observed_at is not None:
        observed_at_str = gpu_observed_at
    if gpu_unreadable or (not gpu_missing and gpu is None):
        resource_freshness = "unavailable"
    elif gpu_missing:
        resource_freshness = "missing"
    elif agent_state == "stopped":
        resource_freshness = "stopped"
    elif _parse_iso_utc(gpu_observed_at) is None:
        resource_freshness = "unavailable"
    elif freshness == "fresh":
        agent_gen = agent.get("registration_generation") if agent is not None else None
        gpu_gen = gpu.get("registration_generation") if gpu is not None else None
        if isinstance(agent_gen, str) and isinstance(gpu_gen, str) and agent_gen != gpu_gen:
            resource_freshness = "stale"
        else:
            resource_freshness = "fresh"
    else:
        resource_freshness, gpu_age = _freshness_for_timestamp(gpu_observed_at, interval, now_dt)
        if freshness == "stale":
            resource_freshness = "stale"
        if age_seconds is None:
            age_seconds = gpu_age

    visible_gpu_ids: list[int] = []
    reserved_gpu_ids: list[int] = []
    draining_gpu_ids: list[int] = []
    unreserved_gpu_ids: list[int] = []
    usable_unreserved_gpu_ids: list[int] = []
    gpu_slots: list[dict[str, Any]] = []
    group_gpu_usage: dict[str, int] = {}
    group_gpu_usage_known = False
    external_vram_summary: dict[str, Any] | None = None

    if gpu is not None:
        raw_visible = gpu.get("visible_gpu_ids")
        if isinstance(raw_visible, list):
            visible_gpu_ids = sorted({g for g in raw_visible if type(g) is int and g >= 0})
        raw_reserved = gpu.get("reserved_gpu_ids")
        if isinstance(raw_reserved, list):
            reserved_gpu_ids = sorted({g for g in raw_reserved if type(g) is int and g >= 0})
        raw_draining = gpu.get("draining_gpu_ids")
        if isinstance(raw_draining, list):
            draining_gpu_ids = sorted({g for g in raw_draining if type(g) is int and g >= 0})
        ext_raw = gpu.get("external_vram")
        if not isinstance(ext_raw, Mapping):
            policy_raw = gpu.get("gpu_policy")
            if isinstance(policy_raw, Mapping) and isinstance(policy_raw.get("external_vram"), Mapping):
                ext_raw = policy_raw["external_vram"]
        if isinstance(ext_raw, Mapping):
            external_vram_summary = dict(ext_raw)

    all_gpu_ids = sorted(set(visible_gpu_ids) | set(reserved_gpu_ids))

    if resource_freshness != "fresh" or freshness in {"missing", "unavailable", "stale", "stopped"} or gpu is None:
        # Stale/offline/missing machines render unknown slots and never inflate unreserved_gpus.
        for gid in all_gpu_ids:
            gpu_slots.append(
                {
                    "gpu_id": gid,
                    "state": "unknown",
                    "reservation_id": None,
                    "task_id": None,
                    "task_name": None,
                    "group_name": None,
                    "attempt_id": None,
                }
            )
        if freshness != "fresh":
            warnings.append(f"agent_{freshness}")
        if resource_freshness != "fresh" and f"resource_{resource_freshness}" not in warnings:
            warnings.append(f"resource_{resource_freshness}")
    else:
        visible_set = set(visible_gpu_ids)
        reserved_set = set(reserved_gpu_ids)
        draining_set = set(draining_gpu_ids) | (reserved_set - visible_set)
        draining_gpu_ids = sorted(draining_set)
        unreserved_gpu_ids = [gid for gid in visible_gpu_ids if gid not in reserved_set]

        # External VRAM skip-busy gating per machine's own published policy.
        usable_unreserved_gpu_ids, skipped_busy_gpu_ids = order_free_gpus_by_external_vram(
            unreserved_gpu_ids,
            external_vram_summary,
        )
        skipped_busy_set = set(skipped_busy_gpu_ids)
        if (
            isinstance(external_vram_summary, Mapping)
            and external_vram_summary.get("policy") == "skip-busy"
            and external_vram_summary.get("status") != "available"
        ):
            warnings.append("external_vram_unavailable")

        # Check snapshot consistency between gpu.json and summary.json.
        summary_reserved = (
            sorted({g for g in summary.get("reserved_gpu_ids", []) if type(g) is int and g >= 0})
            if summary is not None and isinstance(summary.get("reserved_gpu_ids"), list)
            else None
        )
        snapshots_consistent = (
            summary is not None
            and summary.get("observed_at") == gpu.get("observed_at")
            and summary_reserved == reserved_gpu_ids
        )
        raw_reservations = summary.get("machine_reservations") if summary is not None else None
        reservations_structurally_valid = isinstance(raw_reservations, list) and all(
            isinstance(res, Mapping)
            and isinstance(res.get("gpu_ids"), list)
            and all(type(g) is int and g >= 0 for g in res["gpu_ids"])
            and isinstance(res.get("state"), str)
            and res["state"] in {"active", "provisional"}
            for res in raw_reservations
        )
        attribution_trustworthy = snapshots_consistent and reservations_structurally_valid
        group_gpu_usage_known = len(reserved_gpu_ids) == 0 or attribution_trustworthy
        if not snapshots_consistent and reserved_gpu_ids:
            warnings.append("snapshot_timestamp_mismatch")
        elif snapshots_consistent and not reservations_structurally_valid and reserved_gpu_ids:
            warnings.append("malformed_machine_reservations")

        reservations_by_gpu: dict[int, Mapping[str, Any]] = {}
        if attribution_trustworthy and isinstance(raw_reservations, list):
            for res in raw_reservations:
                valid_gids = [g for g in res["gpu_ids"] if g in reserved_set]
                for gid in valid_gids:
                    reservations_by_gpu[gid] = res
                res_group = res.get("group_name")
                if isinstance(res_group, str) and res_group and res.get("state") in {"active", "provisional"}:
                    group_gpu_usage[res_group] = group_gpu_usage.get(res_group, 0) + len(valid_gids)

        for gid in all_gpu_ids:
            if gid in draining_set or (gid in reserved_set and gid not in visible_set):
                gpu_slots.append(
                    {
                        "gpu_id": gid,
                        "state": "draining",
                        "reservation_id": None,
                        "task_id": None,
                        "task_name": None,
                        "group_name": None,
                        "attempt_id": None,
                    }
                )
                continue
            if gid in reserved_set:
                matched = reservations_by_gpu.get(gid) if snapshots_consistent else None
                if matched is not None and matched.get("state") in {"active", "provisional"}:
                    task_id = matched.get("task_id") if isinstance(matched.get("task_id"), str) else None
                    task_name: str | None = None
                    if task_id is not None:
                        try:
                            hydrated = budget.hydrate_task(shared_root, task_id)
                            if hydrated is not None:
                                task_name = hydrated.name
                        except QueueBudgetExhausted:
                            pass
                    slot_state = (
                        "reserved_this_project" if matched.get("state") == "active" else "claiming_this_project"
                    )
                    gpu_slots.append(
                        {
                            "gpu_id": gid,
                            "state": slot_state,
                            "reservation_id": matched.get("reservation_id"),
                            "task_id": task_id,
                            "task_name": task_name,
                            "group_name": matched.get("group_name"),
                            "attempt_id": matched.get("attempt_id"),
                        }
                    )
                    continue
                slot_state = "reserved_other_project" if attribution_trustworthy else "reserved_unattributed"
                gpu_slots.append(
                    {
                        "gpu_id": gid,
                        "state": slot_state,
                        "reservation_id": None,
                        "task_id": None,
                        "task_name": None,
                        "group_name": None,
                        "attempt_id": None,
                    }
                )
                continue
            if gid in skipped_busy_set:
                gpu_slots.append(
                    {
                        "gpu_id": gid,
                        "state": "unreserved_external_vram",
                        "reservation_id": None,
                        "task_id": None,
                        "task_name": None,
                        "group_name": None,
                        "attempt_id": None,
                    }
                )
                continue
            gpu_slots.append(
                {
                    "gpu_id": gid,
                    "state": "unreserved",
                    "reservation_id": None,
                    "task_id": None,
                    "task_name": None,
                    "group_name": None,
                    "attempt_id": None,
                }
            )

    cpu_lane = (
        _read_local_cpu_lane(runtime_root, budget, now_dt)
        if is_local
        else {"observable": False, "capacity_slots": None, "reserved_slots": None}
    )
    idle_job = (
        _read_local_idle_job(runtime_root, budget, agent_fresh=(freshness == "fresh"))
        if is_local
        else {"observable": False, "state": None, "training_admission_impact": None}
    )

    machine_view = {
        "machine_name": machine_name,
        "is_local": is_local,
        "agent_state": agent_state,
        "freshness": freshness,
        "resource_freshness": resource_freshness,
        "observed_at": observed_at_str,
        "age_seconds": age_seconds,
        "visible_gpu_ids": visible_gpu_ids,
        "reserved_gpu_ids": reserved_gpu_ids,
        "unreserved_gpu_ids": unreserved_gpu_ids,
        "usable_unreserved_gpu_ids": usable_unreserved_gpu_ids,
        "draining_gpu_ids": draining_gpu_ids,
        "gpu_slots": gpu_slots,
        "external_vram": external_vram_summary,
        "cpu_lane": cpu_lane,
        "idle_job": idle_job,
        "cursors": {},
        "observed_candidates": {"gpu": None, "cpu": None},
        "waiting_candidates": [],
        "external_blockers": [],
        "route_truncated": False,
        "warnings": warnings,
    }
    return machine_view, group_gpu_usage, group_gpu_usage_known


def _eligible_machines_for_task(
    task: TaskRecord,
    group_record: Mapping[str, Any] | None,
    all_machines: list[str],
) -> list[str]:
    if task.placement_runtime.get("queue_scope") == "home":
        home = task.placement_policy.get("home_machine")
        return [home] if isinstance(home, str) and home else []
    candidates: list[str] = []
    if group_record is not None:
        worker_set = group_record.get("worker_set")
        if isinstance(worker_set, Mapping):
            pool = sorted(m for m, w in worker_set.items() if isinstance(w, Mapping) and w.get("state") == "active")
        else:
            pool = all_machines
    else:
        pool = all_machines
    for m in pool:
        if task_machine_matches(task, m):
            candidates.append(m)
    return candidates


def _classify_gpu_fit_and_reason(
    *,
    task: TaskRecord,
    machine_view: Mapping[str, Any],
    admission_role: str,
    gpu_limit_gpus: int | None,
    group_used_gpus: int,
    group_gpu_usage_known: bool = True,
    has_primary_demand: bool,
    hol_blocker_task_id: str | None,
    is_observed_candidate: bool,
    now_dt: datetime,
) -> tuple[str, str, str | None, str | None]:
    """Return ``(fit, reason, blocked_by_task_id, offer_delayed_until)`` for one GPU Task."""
    offer_delayed_until: str | None = None
    if (
        task.placement_runtime.get("queue_scope") == "home"
        and task.placement_policy.get("sharing_mode") == "spillover"
        and task.placement_policy.get("home_machine") == machine_view["machine_name"]
    ):
        offer_raw = task.placement_runtime.get("offer_eligible_at")
        offer_dt = _parse_iso_utc(offer_raw)
        if offer_dt is not None and offer_dt > now_dt and isinstance(offer_raw, str):
            offer_delayed_until = offer_raw

    if machine_view["freshness"] != "fresh" or machine_view["resource_freshness"] != "fresh":
        return "unknown", "machine_unavailable", None, offer_delayed_until

    req = task.spec.requested_gpus
    visible_count = len(machine_view["visible_gpu_ids"])
    unreserved_count = len(machine_view["unreserved_gpu_ids"])
    usable_count = len(machine_view["usable_unreserved_gpu_ids"])

    # Permanent infeasibility checked BEFORE transient group_gpu_limit (§3.3).
    if req > visible_count or (gpu_limit_gpus is not None and req > gpu_limit_gpus):
        return "infeasible_width", "infeasible_width", None, offer_delayed_until

    if req > unreserved_count:
        fit = "needs_more_gpus"
    elif req > usable_count:
        fit = "external_vram_hold"
    else:
        fit = "fits"

    if admission_role == "borrow" and has_primary_demand:
        return fit, "borrow_waiting_primary", None, offer_delayed_until

    if gpu_limit_gpus is not None:
        if group_used_gpus + req > gpu_limit_gpus:
            return "needs_more_gpus", "group_gpu_limit", None, offer_delayed_until
        if not group_gpu_usage_known and len(machine_view["reserved_gpu_ids"]) + req > gpu_limit_gpus:
            return "unknown", "unresolved", None, offer_delayed_until

    if hol_blocker_task_id is not None:
        return fit, "blocked_behind_hol", hol_blocker_task_id, offer_delayed_until

    if fit == "needs_more_gpus":
        return fit, "hol_waiting_gpus", None, offer_delayed_until

    if fit == "external_vram_hold":
        return fit, "external_vram_hold", None, offer_delayed_until

    if is_observed_candidate:
        return "fits", "first_observed_candidate", None, offer_delayed_until
    return "fits", "queued", None, offer_delayed_until


_CPU_REASON_PRIORITY: dict[str, int] = {
    "first_observed_candidate": 0,
    "hol_waiting_cpus": 1,
    "blocked_behind_hol": 2,
    "borrow_waiting_primary": 3,
    "queued": 4,
    "group_paused": 5,
    "dependency_pending": 6,
    "infeasible_width": 7,
    "unresolved": 8,
    "machine_unavailable": 9,
}


def _classify_cpu_fit_and_reason(
    *,
    task: TaskRecord,
    machine_view: Mapping[str, Any],
    admission_role: str,
    has_primary_demand: bool,
    hol_blocker_task_id: str | None,
    is_observed_candidate: bool,
) -> tuple[str, str, str | None]:
    if machine_view["freshness"] != "fresh":
        return "unknown", "machine_unavailable", None
    cpu_lane = machine_view["cpu_lane"]
    req = task.spec.requested_cpus or 1
    if cpu_lane.get("observable"):
        cap = int(cpu_lane.get("capacity_slots") or 0)
        used = int(cpu_lane.get("reserved_slots") or 0)
        if req > cap:
            return "infeasible_width", "infeasible_width", None
        fit = "fits" if req <= max(0, cap - used) else "needs_more_cpus"
    else:
        # Never infer remote CPU fit (§3.1, §4.2).
        fit = "unknown"
    if admission_role == "borrow" and has_primary_demand:
        return fit, "borrow_waiting_primary", None
    if hol_blocker_task_id is not None:
        return fit, "blocked_behind_hol", hol_blocker_task_id
    if fit == "needs_more_cpus":
        return fit, "hol_waiting_cpus", None
    if is_observed_candidate:
        return fit, "first_observed_candidate", None
    return fit, "queued", None


def _load_ready_cursor_with_fallback(
    target_cfg: RootConfig,
    cursor_namespace: str,
    scope: str,
    budget: QueueObservationBudget,
) -> tuple[ReadyCursor, bool]:
    """Load persisted cursor and report whether a corrupt/unreadable file triggered fallback."""
    path = _cursor_path(target_cfg.shared_root, cursor_namespace, target_cfg.machine_name, scope)  # type: ignore[arg-type]
    if not path.exists():
        return _default_cursor(cursor_namespace, target_cfg.machine_name, scope), False  # type: ignore[arg-type]
    try:
        raw = budget.read_json_cached(path, max_single_bytes=65536, record_type="ready_cursor")
        cursor_obj = raw.get("cursor")
        if not isinstance(cursor_obj, Mapping):
            raise ValueError("cursor missing")
        loaded = load_ready_cursor(
            target_cfg,
            cursor_namespace,
            scope,  # type: ignore[arg-type]
            read_json_fn=budget.read_json_cached,
        )
        # If the persisted file had a non-zero revision or invalid schema, detect fallback.
        expected_rev = cursor_obj.get("revision")
        if type(expected_rev) is not int or expected_rev < 0 or loaded.revision != expected_rev:
            return loaded, True
        if loaded.partition != cursor_obj.get("partition") or loaded.after_name != cursor_obj.get("after_name"):
            return loaded, True
        return loaded, False
    except QueueBudgetExhausted:
        raise
    except (OSError, KeyError, TypeError, ValueError):
        return _default_cursor(cursor_namespace, target_cfg.machine_name, scope), True  # type: ignore[arg-type]


def _scan_machine_queues(
    cfg: RootConfig,
    proj_id: str,
    machine_view: dict[str, Any],
    group_gpu_usage: Mapping[str, int],
    *,
    group_gpu_usage_known: bool = True,
    all_machines: list[str],
    group_filter: str | None,
    budget: QueueObservationBudget,
    now_dt: datetime,
    dependency_waiting_map: dict[str, dict[str, Any]],
    cpu_waiting_map: dict[str, dict[str, Any]],
) -> bool:
    """Scan ready routes for one Machine M using a synthetic read-only RootConfig.

    Returns ``True`` if observation was truncated or incomplete.
    """
    machine_name = machine_view["machine_name"]
    target_cfg = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, machine_name, cfg.runtime_root)

    # Check ready index state without writing.
    ready_state_path = shared_paths(cfg.shared_root)["ready"] / "state.json"
    try:
        state_doc = budget.read_json_cached(ready_state_path, max_single_bytes=65536, record_type="ready_state")
        ready_status = state_doc.get("ready_index")
        if not isinstance(ready_status, Mapping) or ready_status.get("state") != "active":
            machine_view["warnings"].append("ready_index_inactive")
            return False
    except FileNotFoundError:
        # Fresh project with no ready index yet: empty queue.
        return False
    except QueueBudgetExhausted:
        return True
    except (OSError, TypeError, ValueError):
        machine_view["warnings"].append("ready_index_unavailable")
        return True

    incomplete = False
    primary_demand_by_lane: dict[str, bool] = {"gpu": False, "cpu": False}
    hol_blocker_by_lane: dict[str, str | None] = {"gpu": None, "cpu": None}
    hol_blocker_scope_by_lane: dict[str, str | None] = {"gpu": None, "cpu": None}
    seen_waiting_task_ids: set[str] = set()
    seen_external_blocker_ids: set[str] = set()
    found_filtered_group_candidate: dict[str, bool] = {"gpu": False, "cpu": False}

    def dep_scanner(task: TaskRecord) -> DependencyGate:
        return budget.dependency_gate_cached(target_cfg, task)

    for lane in ("gpu", "cpu"):
        for admission_role in ("primary", "borrow"):
            cursor_namespace = f"scheduler-{proj_id}-{admission_role}-{lane}"
            cursors_for_pass: dict[str, ReadyCursor] = {}
            for scope in ("home", "shared"):
                try:
                    cur, cursor_fallback = _load_ready_cursor_with_fallback(
                        target_cfg,
                        cursor_namespace,
                        scope,
                        budget,
                    )
                except QueueBudgetExhausted:
                    incomplete = True
                    return True
                if cursor_fallback:
                    incomplete = True
                    if "cursor_fallback" not in machine_view["warnings"]:
                        machine_view["warnings"].append("cursor_fallback")
                cursors_for_pass[scope] = cur
                machine_view["cursors"][f"{admission_role}_{lane}_{scope}"] = {
                    "catalog_page": cur.catalog_page,
                    "partition": cur.partition,
                    "after_name": cur.after_name,
                    "fallback": cursor_fallback,
                }

            # Phase A: strict _scheduler_observe single-pass for observed_candidates[lane].
            # Never wraps home ahead of shared; stops on first claimable candidate (even HoL),
            # candidate_unresolved, or dependency_pending.
            observed_for_pass: tuple[TaskRecord, str, Mapping[str, Any] | None, int | None] | None = None
            pass_unresolved = False
            if machine_view["observed_candidates"][lane] is None and not (
                admission_role == "borrow" and primary_demand_by_lane[lane]
            ):
                for scope in ("home", "shared"):
                    cur = cursors_for_pass[scope]
                    slice_budget = SliceBudget(
                        WorkBudgetPolicy(
                            record_hard_limit=max(32, budget.max_candidates_per_route),
                            operation_hard_limit=max(64, budget.max_candidates_per_route * 4),
                            soft_deadline_ms=max(1, budget.wall_budget_ms),
                        )
                    )
                    stop_pass = False
                    while True:
                        try:
                            budget.check_wall_time()
                            peek = peek_ready_marker(
                                target_cfg,
                                cursor_namespace,
                                scope,
                                cur,
                                slice_budget,
                                read_only=True,
                                resumable=True,
                                read_json_fn=budget.read_json_cached,
                            )
                        except QueueBudgetExhausted:
                            incomplete = True
                            stop_pass = True
                            break
                        cur = peek.cursor
                        if peek.exhausted:
                            incomplete = True
                            stop_pass = True
                            break
                        if peek.unresolved:
                            pass_unresolved = True
                            stop_pass = True
                            break
                        if peek.reference is None:
                            # Reached route tail (wrapped=True) -> move from home to shared.
                            break
                        try:
                            classification = classify_ready_marker(
                                target_cfg,
                                peek.reference,
                                read_only=True,
                                should_request_repair=False,
                                read_json_fn=budget.read_json_cached,
                                load_task_fn=budget.hydrate_task,
                                read_submission_state_fn=budget.read_submission_state_cached,
                                read_group_fn=budget.read_group_cached,
                                scan_dependencies=dep_scanner,
                            )
                        except QueueBudgetExhausted:
                            incomplete = True
                            stop_pass = True
                            break
                        if classification.classification == "permanently_stale":
                            continue
                        if classification.classification == "temporarily_unavailable":
                            if classification.reason == "dependency_pending":
                                incomplete = True
                                stop_pass = True
                                break
                            if classification.reason.startswith("dependency_"):
                                continue
                            # Mirrors _scheduler_candidate: other temporarily_unavailable => candidate_unresolved
                            pass_unresolved = True
                            stop_pass = True
                            break
                        if classification.classification != "claimable" or classification.task is None:
                            pass_unresolved = True
                            stop_pass = True
                            break
                        task = classification.task
                        if (lane == "cpu") != task.spec.is_cpu_only:
                            continue
                        if not task_machine_matches(task, machine_name):
                            continue
                        group_record, gpu_limit, role_match, group_unresolved = _check_group_for_machine(
                            cfg.shared_root, task, machine_name, admission_role, budget
                        )
                        if group_unresolved:
                            pass_unresolved = True
                            stop_pass = True
                            break
                        if not role_match:
                            continue
                        if lane == "gpu" and gpu_limit is not None and task.spec.requested_gpus > gpu_limit:
                            continue
                        observed_for_pass = (task, scope, group_record, gpu_limit)
                        stop_pass = True
                        break
                    if stop_pass:
                        break

                if pass_unresolved and admission_role == "primary":
                    primary_demand_by_lane[lane] = True
                if observed_for_pass is not None:
                    obs_task, obs_scope, _obs_group, obs_limit = observed_for_pass
                    if lane == "gpu":
                        grp_used = group_gpu_usage.get(obs_task.group_name, 0) if obs_task.group_name else 0
                        fit, reason, _, _ = _classify_gpu_fit_and_reason(
                            task=obs_task,
                            machine_view=machine_view,
                            admission_role=admission_role,
                            gpu_limit_gpus=obs_limit,
                            group_used_gpus=grp_used,
                            group_gpu_usage_known=group_gpu_usage_known,
                            has_primary_demand=False,
                            hol_blocker_task_id=None,
                            is_observed_candidate=True,
                            now_dt=now_dt,
                        )
                        if admission_role == "primary" and reason not in {"infeasible_width", "group_gpu_limit"}:
                            primary_demand_by_lane[lane] = True
                        if reason in {"hol_waiting_gpus", "external_vram_hold"}:
                            hol_blocker_by_lane["gpu"] = obs_task.task_id
                            hol_blocker_scope_by_lane["gpu"] = obs_scope
                    else:
                        fit, reason, _ = _classify_cpu_fit_and_reason(
                            task=obs_task,
                            machine_view=machine_view,
                            admission_role=admission_role,
                            has_primary_demand=False,
                            hol_blocker_task_id=None,
                            is_observed_candidate=True,
                        )
                        if admission_role == "primary" and reason not in {"infeasible_width"}:
                            primary_demand_by_lane[lane] = True
                        if reason == "hol_waiting_cpus":
                            hol_blocker_by_lane["cpu"] = obs_task.task_id
                            hol_blocker_scope_by_lane["cpu"] = obs_scope
                    # Only record primary candidate as observed_candidate if it is not skipped
                    # (or if no borrow pass will supersede a skipped infeasible primary candidate).
                    if not (admission_role == "primary" and reason in {"infeasible_width", "group_gpu_limit"}):
                        machine_view["observed_candidates"][lane] = {
                            "task_id": obs_task.task_id,
                            "selection_scope": "project",
                            "fit": fit,
                            "admission": "unverified",
                            "reason": reason,
                        }

            # Phase B: Extended waiting_candidates with mandatory single-revolution ring wrap.
            for scope in ("home", "shared"):
                start_cursor = cursors_for_pass[scope]
                cur = start_cursor
                has_start_offset = (
                    (start_cursor.catalog_page or 0) != 0
                    or start_cursor.partition is not None
                    or start_cursor.after_name is not None
                )
                wrapped_once = False
                wrapped_hol_blocker: str | None = None
                visited_markers: set[tuple[str, str]] = set()
                route_candidates = 0
                slice_budget = SliceBudget(
                    WorkBudgetPolicy(
                        record_hard_limit=max(64, budget.max_candidates_per_route * 2),
                        operation_hard_limit=max(128, budget.max_candidates_per_route * 6),
                        soft_deadline_ms=max(1, budget.wall_budget_ms),
                    )
                )
                while True:
                    try:
                        budget.check_wall_time()
                        peek = peek_ready_marker(
                            target_cfg,
                            cursor_namespace,
                            scope,
                            cur,
                            slice_budget,
                            read_only=True,
                            resumable=True,
                            read_json_fn=budget.read_json_cached,
                        )
                    except QueueBudgetExhausted:
                        incomplete = True
                        break
                    cur = peek.cursor
                    if peek.exhausted:
                        incomplete = True
                        break
                    if peek.unresolved:
                        incomplete = True
                        break
                    if peek.reference is None:
                        if wrapped_once or not has_start_offset:
                            break
                        wrapped_once = True
                        continue
                    marker_key = (peek.reference.partition, peek.reference.marker_name)
                    if marker_key in visited_markers:
                        break
                    visited_markers.add(marker_key)
                    hit_start_boundary = (
                        wrapped_once
                        and start_cursor.partition is not None
                        and start_cursor.after_name is not None
                        and peek.reference.partition == start_cursor.partition
                        and peek.reference.marker_name == start_cursor.after_name
                    )

                    try:
                        classification = classify_ready_marker(
                            target_cfg,
                            peek.reference,
                            read_only=True,
                            should_request_repair=False,
                            read_json_fn=budget.read_json_cached,
                            load_task_fn=budget.hydrate_task,
                            read_submission_state_fn=budget.read_submission_state_cached,
                            read_group_fn=budget.read_group_cached,
                            scan_dependencies=dep_scanner,
                        )
                    except QueueBudgetExhausted:
                        incomplete = True
                        break

                    if classification.classification == "permanently_stale":
                        if hit_start_boundary:
                            break
                        continue

                    task = classification.task
                    if task is None:
                        if hit_start_boundary:
                            break
                        continue
                    if (lane == "cpu") != task.spec.is_cpu_only:
                        if hit_start_boundary:
                            break
                        continue
                    if not task_machine_matches(task, machine_name):
                        if hit_start_boundary:
                            break
                        continue

                    # Handle dependency waiting / blocked separately.
                    if classification.classification == "temporarily_unavailable" and classification.reason in {
                        "dependency_waiting",
                        "dependency_blocked",
                    }:
                        if group_filter is None or task.group_name == group_filter:
                            if task.task_id not in dependency_waiting_map:
                                gate = dep_scanner(task)
                                unmet = [item["task_id"] for item in gate.reasons if "task_id" in item]
                                dependency_waiting_map[task.task_id] = {
                                    "task_id": task.task_id,
                                    "name": task.name,
                                    "group_name": task.group_name,
                                    "requested_gpus": task.spec.requested_gpus if not task.spec.is_cpu_only else 0,
                                    "requested_cpus": (task.spec.requested_cpus or 1) if task.spec.is_cpu_only else 0,
                                    "unmet_dependency_ids": unmet or list(task.depends_on_task_ids),
                                }
                        if hit_start_boundary:
                            break
                        continue

                    # Check group worker membership and role.
                    group_record, gpu_limit, role_match, group_unresolved = _check_group_for_machine(
                        cfg.shared_root, task, machine_name, admission_role, budget
                    )
                    if not group_unresolved and not role_match:
                        if hit_start_boundary:
                            break
                        continue

                    if task.task_id in seen_waiting_task_ids:
                        if hit_start_boundary:
                            break
                        continue

                    active_hol_scope: str | None = None
                    grp_used = 0
                    if (
                        classification.classification == "temporarily_unavailable"
                        and classification.reason == "group_paused"
                    ):
                        fit = "unknown"
                        reason = "group_paused"
                        blocked_by = None
                        offer_until = None
                    elif (
                        classification.classification == "temporarily_unavailable"
                        and classification.reason == "dependency_pending"
                    ):
                        fit = "unknown"
                        reason = "dependency_pending"
                        blocked_by = None
                        offer_until = None
                    elif classification.classification != "claimable" or group_unresolved:
                        fit = "unknown"
                        reason = "unresolved"
                        blocked_by = None
                        offer_until = None
                    else:
                        obs_cand = machine_view["observed_candidates"][lane]
                        is_obs = obs_cand is not None and obs_cand["task_id"] == task.task_id
                        # Never let a wrapped display candidate override the active observation's HoL blocker.
                        active_hol_id = (
                            None
                            if is_obs
                            else (
                                wrapped_hol_blocker
                                if wrapped_once and wrapped_hol_blocker is not None
                                else (None if hol_blocker_by_lane[lane] == task.task_id else hol_blocker_by_lane[lane])
                            )
                        )
                        active_hol_scope = (
                            scope
                            if wrapped_once and wrapped_hol_blocker is not None
                            else hol_blocker_scope_by_lane[lane]
                        )
                        if lane == "gpu":
                            grp_used = group_gpu_usage.get(task.group_name, 0) if task.group_name else 0
                            fit, reason, blocked_by, offer_until = _classify_gpu_fit_and_reason(
                                task=task,
                                machine_view=machine_view,
                                admission_role=admission_role,
                                gpu_limit_gpus=gpu_limit,
                                group_used_gpus=grp_used,
                                group_gpu_usage_known=group_gpu_usage_known,
                                has_primary_demand=primary_demand_by_lane["gpu"],
                                hol_blocker_task_id=active_hol_id,
                                is_observed_candidate=is_obs,
                                now_dt=now_dt,
                            )
                            if admission_role == "primary" and reason not in {
                                "infeasible_width",
                                "group_gpu_limit",
                                "group_paused",
                            }:
                                primary_demand_by_lane["gpu"] = True
                            if reason in {"hol_waiting_gpus", "external_vram_hold"}:
                                if wrapped_once:
                                    if wrapped_hol_blocker is None:
                                        wrapped_hol_blocker = task.task_id
                                elif hol_blocker_by_lane["gpu"] is None:
                                    hol_blocker_by_lane["gpu"] = task.task_id
                                    hol_blocker_scope_by_lane["gpu"] = scope
                        else:
                            fit, reason, blocked_by = _classify_cpu_fit_and_reason(
                                task=task,
                                machine_view=machine_view,
                                admission_role=admission_role,
                                has_primary_demand=primary_demand_by_lane["cpu"],
                                hol_blocker_task_id=active_hol_id,
                                is_observed_candidate=is_obs,
                            )
                            offer_until = None
                            if admission_role == "primary" and reason not in {"infeasible_width", "group_paused"}:
                                primary_demand_by_lane["cpu"] = True
                            if reason == "hol_waiting_cpus":
                                if wrapped_once:
                                    if wrapped_hol_blocker is None:
                                        wrapped_hol_blocker = task.task_id
                                elif hol_blocker_by_lane["cpu"] is None:
                                    hol_blocker_by_lane["cpu"] = task.task_id
                                    hol_blocker_scope_by_lane["cpu"] = scope

                    # Honest --group G filtering (§3.4): surface ANY higher-priority active-pass external candidate ahead of G.
                    # Wrapped display entries sit behind the cursor and must never assert priority over an active-pass candidate.
                    if group_filter is not None and task.group_name != group_filter:
                        if (
                            not wrapped_once
                            and not found_filtered_group_candidate[lane]
                            and task.task_id not in seen_external_blocker_ids
                            and reason not in {"group_paused", "infeasible_width"}
                        ):
                            seen_external_blocker_ids.add(task.task_id)
                            machine_view["external_blockers"].append(
                                {
                                    "task_id": task.task_id,
                                    "group_name": task.group_name,
                                    "lane": lane,
                                    "requested_gpus": task.spec.requested_gpus if lane == "gpu" else 0,
                                    "reason": reason,
                                }
                            )
                        if hit_start_boundary:
                            break
                        continue

                    if not wrapped_once and group_filter is not None and task.group_name == group_filter:
                        found_filtered_group_candidate[lane] = True

                    # Exact-cap check: only mark partial when a (max_candidates_per_route + 1)-th candidate exists.
                    if route_candidates >= budget.max_candidates_per_route:
                        incomplete = True
                        machine_view["route_truncated"] = True
                        if "route_truncated" not in machine_view["warnings"]:
                            machine_view["warnings"].append("route_truncated")
                        budget.mark_exhausted("route_candidates")
                        break

                    seen_waiting_task_ids.add(task.task_id)
                    route_candidates += 1
                    eligible = _eligible_machines_for_task(task, group_record, all_machines)
                    is_shared = scope == "shared" and len(eligible) > 1
                    entry: dict[str, Any] = {
                        "task_id": task.task_id,
                        "name": task.name,
                        "group_name": task.group_name,
                        "lane": lane,
                        "requested_gpus": task.spec.requested_gpus if lane == "gpu" else 0,
                        "requested_cpus": (task.spec.requested_cpus or 1) if lane == "cpu" else 0,
                        "queue_scope": scope,
                        "admission_role": admission_role,
                        "shared": is_shared,
                        "wrapped": wrapped_once,
                        "eligible_machines": eligible or [machine_name],
                        "selection_scope": "project",
                        "fit": fit,
                        "admission": "unverified",
                        "reason": reason,
                        "blocked_by_task_id": blocked_by,
                    }
                    if reason == "blocked_behind_hol" and active_hol_scope is not None:
                        entry["blocked_by_scope"] = active_hol_scope
                    if reason == "group_gpu_limit" and gpu_limit is not None:
                        entry["group_used_gpus"] = grp_used
                        entry["gpu_limit_gpus"] = gpu_limit
                    if offer_until is not None:
                        entry["offer_eligible_at"] = offer_until
                    machine_view["waiting_candidates"].append(entry)

                    if lane == "cpu":
                        existing_cpu = cpu_waiting_map.get(task.task_id)
                        if existing_cpu is None or _CPU_REASON_PRIORITY.get(reason, 99) < _CPU_REASON_PRIORITY.get(
                            str(existing_cpu.get("reason")), 99
                        ):
                            cpu_waiting_map[task.task_id] = {
                                "task_id": task.task_id,
                                "name": task.name,
                                "group_name": task.group_name,
                                "requested_cpus": task.spec.requested_cpus or 1,
                                "eligible_machines": eligible or [machine_name],
                                "reason": reason,
                            }

                    if hit_start_boundary:
                        break

    return incomplete


def _check_group_for_machine(
    shared_root: Path,
    task: TaskRecord,
    machine_name: str,
    admission_role: str,
    budget: QueueObservationBudget,
) -> tuple[Mapping[str, Any] | None, int | None, bool, bool]:
    """Return ``(group_record, gpu_limit_gpus, role_matches, unresolved)``."""
    if task.group_name is None:
        return None, None, admission_role == "primary", False
    try:
        group_doc = budget.read_group_cached(shared_root, task.group_name)
    except QueueBudgetExhausted:
        raise
    except (
        FileNotFoundError,
        GroupRecordNotFound,
        GroupNotPublished,
        GroupPublicationUnavailable,
        OSError,
        ValueError,
    ):
        return None, None, False, True
    group_record = group_doc.get("group")
    if not isinstance(group_record, Mapping):
        return None, None, False, True
    worker_set = group_record.get("worker_set")
    if not isinstance(worker_set, Mapping):
        return group_record, None, False, True
    worker = worker_set.get(machine_name)
    if not isinstance(worker, Mapping) or worker.get("state") != "active":
        return group_record, None, False, False
    role = worker.get("scheduling_role", "primary")
    gpu_limit = worker.get("gpu_limit_gpus")
    if gpu_limit is not None and type(gpu_limit) is not int:
        return group_record, None, False, True
    return group_record, gpu_limit, role == admission_role, False


def _build_shared_pools(machines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate deduplicated shared candidate pools across Machines."""
    pools: dict[tuple[tuple[str, ...], str], list[dict[str, Any]]] = {}
    seen_in_pool: dict[tuple[tuple[str, ...], str], set[str]] = {}
    for machine in machines:
        for cand in machine["waiting_candidates"]:
            if not cand.get("shared") or cand.get("lane") != "gpu":
                continue
            eligible = tuple(sorted(cand.get("eligible_machines") or (machine["machine_name"],)))
            if len(eligible) <= 1:
                continue
            key = (eligible, str(cand.get("admission_role") or "primary"))
            seen = seen_in_pool.setdefault(key, set())
            if cand["task_id"] in seen:
                continue
            seen.add(cand["task_id"])
            pools.setdefault(key, []).append(
                {
                    "task_id": cand["task_id"],
                    "name": cand["name"],
                    "group_name": cand["group_name"],
                    "requested_gpus": cand["requested_gpus"],
                    "requested_cpus": cand["requested_cpus"],
                }
            )
    result: list[dict[str, Any]] = []
    for (eligible, role), tasks in sorted(pools.items()):
        result.append(
            {
                "eligible_machines": list(eligible),
                "admission_role": role,
                "tasks": tasks,
            }
        )
    return result


def _build_next_actions(
    machines: list[dict[str, Any]],
    dependency_waiting: list[dict[str, Any]],
    *,
    explicit_project: str | None,
) -> list[str]:
    project_args = f" -p {shlex.quote(explicit_project)}" if explicit_project else ""
    actions: list[str] = []

    # Prioritize HoL blocker or blocked head candidate for `qexp why`.
    for machine in machines:
        for cand in machine["waiting_candidates"]:
            if cand.get("reason") in {
                "hol_waiting_gpus",
                "external_vram_hold",
                "infeasible_width",
                "group_gpu_limit",
                "group_paused",
            }:
                actions.append(f"qexp why {cand['task_id']}{project_args}")
                break
        if actions:
            break

    if not actions:
        for machine in machines:
            if machine["waiting_candidates"]:
                first_id = machine["waiting_candidates"][0]["task_id"]
                actions.append(f"qexp why {first_id}{project_args}")
                break

    if not actions and dependency_waiting:
        actions.append(f"qexp why {dependency_waiting[0]['task_id']}{project_args}")

    if any(m["freshness"] != "fresh" or m["resource_freshness"] != "fresh" for m in machines):
        actions.append(f"qexp doctor{project_args}")

    if not actions:
        actions.append(f"qexp ps{project_args}")

    return actions[:2]


def build_queue_view(
    cfg: RootConfig,
    *,
    selection_source: str = "cwd",
    worker: str | None = None,
    group: str | None = None,
    local_machine_name: str | None = None,
    local_runtime_root: Path | None = None,
    explicit_project: str | None = None,
    budget: QueueObservationBudget | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build one bounded, strictly zero-side-effect queue view payload."""
    active_budget = budget or QueueObservationBudget()
    now_dt = now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc)
    observed_at = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z") if now is not None else utc_now()
    proj_id = compute_project_id(cfg.shared_root)
    project_block = {
        "path": str(cfg.project_root),
        "project_id": proj_id,
        "source": selection_source,
    }
    filters_block = {"worker": worker, "group": group}

    scheduling_model, active_features = _detect_scheduling_model(cfg, active_budget)
    if scheduling_model != SUPPORTED_SCHEDULING_MODEL:
        return {
            "schema_version": SCHEMA_VERSION,
            "scheduling_model": scheduling_model,
            "active_features": active_features,
            "project": project_block,
            "observed_at": observed_at,
            "filters": filters_block,
            "completeness": "unsupported",
            "observation_budget": active_budget.to_dict(),
            "summary": None,
            "machines": [],
            "shared_pools": [],
            "dependency_waiting": [],
            "cpu_waiting": [],
            "next_actions": [],
            "error": {
                "code": "unsupported_scheduling_model",
                "message": (
                    f"Unsupported Project scheduling model {scheduling_model!r}; "
                    "upgrade qqtools to inspect this Project's queue."
                ),
            },
        }

    partial = False
    try:
        selected_machines, all_registered = _discover_machines(cfg.shared_root, active_budget, worker_filter=worker)
    except QueueBudgetExhausted:
        selected_machines, all_registered = [], []
        partial = True
    if active_budget.has_more_machines:
        partial = True

    resolved_local_machine = local_machine_name
    if resolved_local_machine is None and local_runtime_root is not None:
        try:
            resolved_local_machine = _resolve_local_machine_binding_budgeted(
                local_runtime_root, cfg, proj_id, active_budget
            )
        except QueueBudgetExhausted:
            partial = True

    if group is not None:
        try:
            _validate_group_filter(cfg.shared_root, group, active_budget)
        except QueueBudgetExhausted:
            partial = True

    machines: list[dict[str, Any]] = []
    dependency_waiting_map: dict[str, dict[str, Any]] = {}
    cpu_waiting_map: dict[str, dict[str, Any]] = {}

    for machine_name in selected_machines:
        is_local = resolved_local_machine is not None and machine_name == resolved_local_machine
        try:
            machine_view, group_gpu_usage, group_gpu_usage_known = _observe_machine_state(
                cfg.shared_root,
                machine_name,
                is_local=is_local,
                runtime_root=local_runtime_root if is_local else None,
                budget=active_budget,
                now_dt=now_dt,
            )
            scan_partial = _scan_machine_queues(
                cfg,
                proj_id,
                machine_view,
                group_gpu_usage,
                group_gpu_usage_known=group_gpu_usage_known,
                all_machines=all_registered,
                group_filter=group,
                budget=active_budget,
                now_dt=now_dt,
                dependency_waiting_map=dependency_waiting_map,
                cpu_waiting_map=cpu_waiting_map,
            )
            if scan_partial:
                partial = True
            machines.append(machine_view)
        except QueueBudgetExhausted:
            partial = True
            break

    if active_budget.exhausted_reason is not None or active_budget.has_more_machines:
        partial = True

    shared_pools = _build_shared_pools(machines)
    dependency_waiting = list(dependency_waiting_map.values())
    cpu_waiting = list(cpu_waiting_map.values())

    # Deduplicated summary aggregation (§6).
    unique_queued_task_ids: set[str] = set()
    stale_machine_count = 0
    visible_gpus = 0
    reserved_visible_gpus = 0
    draining_gpus = 0
    unreserved_gpus = 0
    unknown_gpus = 0

    for machine in machines:
        for cand in machine["waiting_candidates"]:
            unique_queued_task_ids.add(cand["task_id"])
        is_fresh_machine = machine["freshness"] == "fresh" and machine["resource_freshness"] == "fresh"
        if not is_fresh_machine:
            stale_machine_count += 1
            unknown_gpus += sum(1 for slot in machine["gpu_slots"] if slot.get("state") == "unknown")
        else:
            vis_set = set(machine["visible_gpu_ids"])
            res_set = set(machine["reserved_gpu_ids"])
            visible_gpus += len(vis_set)
            reserved_visible_gpus += len(vis_set & res_set)
            draining_gpus += len(machine["draining_gpu_ids"])
            unreserved_gpus += len(machine["unreserved_gpu_ids"])

    for cpu_item in cpu_waiting:
        unique_queued_task_ids.add(cpu_item["task_id"])

    summary = {
        "machine_count": len(machines),
        "stale_machine_count": stale_machine_count,
        "visible_gpus": visible_gpus,
        "reserved_visible_gpus": reserved_visible_gpus,
        "draining_gpus": draining_gpus,
        "unreserved_gpus": unreserved_gpus,
        "unknown_gpus": unknown_gpus,
        "queued_tasks": len(unique_queued_task_ids),
        "dependency_waiting_tasks": len(dependency_waiting),
    }

    next_actions = _build_next_actions(machines, dependency_waiting, explicit_project=explicit_project)

    return {
        "schema_version": SCHEMA_VERSION,
        "scheduling_model": scheduling_model,
        "active_features": active_features,
        "project": project_block,
        "observed_at": observed_at,
        "filters": filters_block,
        "completeness": "partial" if partial else "complete",
        "observation_budget": active_budget.to_dict(),
        "summary": summary,
        "machines": machines,
        "shared_pools": shared_pools,
        "dependency_waiting": dependency_waiting,
        "cpu_waiting": cpu_waiting,
        "next_actions": next_actions,
    }


__all__ = [
    "DEFAULT_MAX_CANDIDATES_PER_ROUTE",
    "DEFAULT_MAX_FILE_READS",
    "DEFAULT_MAX_MACHINES",
    "DEFAULT_MAX_TASK_HYDRATIONS",
    "DEFAULT_MAX_TOTAL_BYTES",
    "DEFAULT_WALL_BUDGET_MS",
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEDULING_MODEL",
    "QueueBudgetExhausted",
    "QueueFilterError",
    "QueueObservationBudget",
    "build_queue_view",
]
