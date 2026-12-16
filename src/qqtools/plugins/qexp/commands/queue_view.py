"""Bounded, strictly zero-side-effect observation engine for `qexp queue`."""

from __future__ import annotations

import heapq
import json
import math
import os
import re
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
from ..runtime.dependencies import DependencyGate, _cleanup_pending
from ..runtime.gather import GatherSlotRecord, read_gather_slot, validate_gather_target_capability
from ..runtime.gather_policy import (
    GatherPolicyDecision,
    evaluate_gather_competitor_admission,
    evaluate_gather_policy,
    gather_primary_demand_state,
)
from ..runtime.group_cancellation import has_active_cancellation
from ..runtime.group_namespace import (
    GroupNotPublished,
    GroupPublicationUnavailable,
    GroupRecordNotFound,
    group_directory,
    read_group,
)
from ..runtime.lease import decode_lease_policy
from ..runtime.observation.event_log import EventLogCorruptionError, decode_frames, events_root
from ..runtime.operation_store import operation_exists
from ..runtime.paths import local_paths, shared_paths, task_path
from ..runtime.placement import base_placement, fits_worker_gpu_limit, task_machine_matches
from ..runtime.project_format import (
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    UnsupportedFormatError,
    schema_version_path,
)
from ..runtime.project_format import project_id as compute_project_id
from ..runtime.queue_contracts import MachineView
from ..runtime.ready_v3 import (
    READY_V3_SCHEMA_VERSION,
    BucketEntry,
    MatchedBucket,
    ready_v3_bucket_page_path,
    ready_v3_dirty_dir,
    ready_v3_owner_manifest_path,
    ready_v3_owner_subsets_path,
    ready_v3_owners_path,
    ready_v3_state_path,
)
from ..runtime.records import TaskRecord, normalize_group_record, utc_now, validate_identifier
from ..runtime.store import JSONRecordSizeError
from ..runtime.submission_control import SubmissionControlUnavailable, read_submission_state

SCHEMA_VERSION = 1
SCHEDULING_MODEL = "ranked_queue_v1"

DEFAULT_MAX_MACHINES = 32
DEFAULT_MAX_CANDIDATES_PER_ROUTE = 32
DEFAULT_MAX_FILE_READS = 256
DEFAULT_MAX_TASK_HYDRATIONS = 128
DEFAULT_MAX_TOTAL_BYTES = 2 * 1024 * 1024  # 2 MiB
DEFAULT_WALL_BUDGET_MS = 1500
_DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 10.0
_MAX_HEARTBEAT_FUTURE_SKEW_SECONDS = 5.0
_SEQ_FILE_RE = re.compile(r"^([0-9]{8})\.(json|jsonl)$")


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
    _corrupt_tasks: dict[str, str] = field(default_factory=dict, init=False)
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
        except FileNotFoundError:
            self._task_cache[task_id] = None
            return None
        except (KeyError, OSError, TypeError, ValueError) as exc:
            self._corrupt_tasks[task_id] = str(exc)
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
    """Verify the Project is an active ranked-queue-v1 Project under the shared budget."""
    active_features: list[str] = [RANKED_QUEUE_CAPABILITY]
    try:
        schema_doc = budget.read_json_cached(schema_version_path(cfg), max_single_bytes=65536, record_type="schema")
    except FileNotFoundError:
        return SCHEDULING_MODEL, active_features
    except QueueBudgetExhausted:
        return SCHEDULING_MODEL, active_features
    except (OSError, TypeError, ValueError) as exc:
        raise UnsupportedFormatError(f"unreadable schema: {exc}") from exc

    schema = schema_doc.get("schema")
    if not isinstance(schema, Mapping):
        raise UnsupportedFormatError(None)
    caps = schema.get("required_capabilities")
    if not isinstance(caps, list) or not all(isinstance(item, str) for item in caps):
        raise UnsupportedFormatError(dict(schema))
    if RANKED_QUEUE_ACTIVATING_FENCE in caps:
        raise UnsupportedFormatError(dict(schema))
    if RANKED_QUEUE_CAPABILITY not in caps:
        raise UnsupportedFormatError(
            dict(schema),
            message=(
                f"Project has not activated {RANKED_QUEUE_CAPABILITY!r}; "
                "wait for automatic peer activation or run "
                "`qexp admin upgrade advance --project PATH --enable-ranked-queue`."
            ),
        )
    features = schema.get("active_features")
    if isinstance(features, list) and all(isinstance(item, str) for item in features):
        active_features = list(features)
        if RANKED_QUEUE_CAPABILITY not in active_features:
            active_features.append(RANKED_QUEUE_CAPABILITY)
    return SCHEDULING_MODEL, active_features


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


def _read_skew_allowance_budgeted(shared_root: Path, budget: QueueObservationBudget) -> float:
    skew_allowance = _MAX_HEARTBEAT_FUTURE_SKEW_SECONDS
    lease_policy_file = shared_paths(shared_root)["lease_policy"]
    try:
        raw_policy = budget.read_json_cached(lease_policy_file, max_single_bytes=65536, record_type="lease_policy")
        policy = decode_lease_policy(raw_policy)
        skew_allowance = max(skew_allowance, float(policy.max_clock_skew_seconds))
    except FileNotFoundError:
        pass
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        pass
    return skew_allowance


def _freshness_for_timestamp(
    timestamp_raw: object,
    interval_seconds: float,
    now_dt: datetime,
    *,
    skew_allowance: float = _MAX_HEARTBEAT_FUTURE_SKEW_SECONDS,
) -> tuple[str, int | None]:
    ts = _parse_iso_utc(timestamp_raw)
    if ts is None:
        return "unavailable", None
    elapsed = (now_dt - ts).total_seconds()
    if elapsed < -skew_allowance:
        return "unavailable", None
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
    skew_allowance: float = _MAX_HEARTBEAT_FUTURE_SKEW_SECONDS,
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
        freshness, age_seconds = _freshness_for_timestamp(
            observed_at_str, interval, now_dt, skew_allowance=skew_allowance
        )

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
        if (agent_gen is not None or gpu_gen is not None) and agent_gen != gpu_gen:
            resource_freshness = "stale"
        else:
            resource_freshness = "fresh"
    else:
        resource_freshness, gpu_age = _freshness_for_timestamp(
            gpu_observed_at, interval, now_dt, skew_allowance=skew_allowance
        )
        if freshness == "stale":
            resource_freshness = "stale"
        if age_seconds is None:
            age_seconds = gpu_age

    visible_gpu_ids: list[int] = []
    reserved_gpu_ids: list[int] = []
    draining_gpu_ids: list[int] = []
    unreserved_gpu_ids: list[int] = []
    usable_unreserved_gpu_ids: list[int] = []
    skipped_busy_gpu_ids: list[int] = []
    gpu_slots: list[dict[str, Any]] = []
    group_gpu_usage: dict[str, int] = {}
    group_gpu_usage_known = False
    external_vram_summary: dict[str, Any] | None = None
    capacity_known = False

    if gpu is not None:
        capacity_known = True
        if "capacity_known" in gpu and gpu.get("capacity_known") is not True:
            capacity_known = False
        policy_raw = gpu.get("gpu_policy") if isinstance(gpu.get("gpu_policy"), Mapping) else {}
        vis_status = gpu.get("visible_status") if "visible_status" in gpu else policy_raw.get("visible_status")
        if vis_status is not None and vis_status not in {"available", "empty"}:
            capacity_known = False
        disc_status = gpu.get("discovery_status") if "discovery_status" in gpu else policy_raw.get("discovery_status")
        if disc_status in {"invalid", "unavailable"}:
            capacity_known = False

        raw_visible = gpu.get("visible_gpu_ids")
        if not isinstance(raw_visible, list) or any(type(g) is not int or g < 0 for g in raw_visible):
            capacity_known = False
        else:
            visible_gpu_ids = sorted(set(raw_visible))

        if "reserved_gpu_ids" in gpu:
            raw_reserved = gpu.get("reserved_gpu_ids")
            if not isinstance(raw_reserved, list) or any(type(g) is not int or g < 0 for g in raw_reserved):
                capacity_known = False
            else:
                reserved_gpu_ids = sorted(set(raw_reserved))

        if "draining_gpu_ids" in gpu:
            raw_draining = gpu.get("draining_gpu_ids")
            if not isinstance(raw_draining, list) or any(type(g) is not int or g < 0 for g in raw_draining):
                capacity_known = False
            else:
                draining_gpu_ids = sorted(set(raw_draining))

        ext_raw = gpu.get("external_vram")
        if not isinstance(ext_raw, Mapping) and isinstance(policy_raw.get("external_vram"), Mapping):
            ext_raw = policy_raw["external_vram"]
        if isinstance(ext_raw, Mapping):
            external_vram_summary = dict(ext_raw)

    all_gpu_ids = sorted(set(visible_gpu_ids) | set(reserved_gpu_ids))

    if (
        resource_freshness != "fresh"
        or freshness in {"missing", "unavailable", "stale", "stopped"}
        or gpu is None
        or not capacity_known
    ):
        capacity_known = False
        # Stale/offline/missing/unknown-capacity machines render unknown slots and never inflate unreserved_gpus.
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
        if freshness == "fresh" and resource_freshness == "fresh":
            warnings.append("gpu_capacity_unknown")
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
        gpu_sig = gpu.get("occupancy_signature")
        summary_sig = summary.get("occupancy_signature") if summary is not None else None
        using_signature = (
            isinstance(gpu_sig, str) and bool(gpu_sig) and isinstance(summary_sig, str) and bool(summary_sig)
        )
        gpu_ts = _parse_iso_utc(gpu.get("observed_at"))
        summary_ts = _parse_iso_utc(summary.get("observed_at")) if summary is not None else None
        timestamps_close = (
            gpu_ts is not None
            and summary_ts is not None
            and abs((summary_ts - gpu_ts).total_seconds()) <= skew_allowance
        )
        if using_signature:
            snapshots_consistent = (
                summary is not None
                and timestamps_close
                and gpu_sig == summary_sig
                and summary_reserved == reserved_gpu_ids
            )
        else:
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
            if using_signature and summary is not None and timestamps_close:
                warnings.append("snapshot_occupancy_mismatch")
            else:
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
        "external_busy_gpu_ids": skipped_busy_gpu_ids,
        "capacity_known": capacity_known,
        "gpu_slots": gpu_slots,
        "external_vram": external_vram_summary,
        "cpu_lane": cpu_lane,
        "idle_job": idle_job,
        "matched_buckets": [],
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
    placement = base_placement(task)
    if group_record is not None:
        worker_set = group_record.get("worker_set")
        pool = all_machines
        if isinstance(worker_set, Mapping):
            width = task.spec.requested_gpus
            pool = []
            for name, worker in worker_set.items():
                if not isinstance(worker, Mapping) or worker.get("state") != "active":
                    continue
                limit = worker.get("gpu_limit_gpus")
                if not width or type(limit) is not int or fits_worker_gpu_limit(width, limit):
                    pool.append(name)
            pool.sort()
    elif placement.mode == "machines":
        registered = set(all_machines)
        pool = [m for m in placement.machines if m in registered] or list(placement.machines)
    else:
        pool = all_machines
    return [m for m in pool if task_machine_matches(task, m)]


def _classify_gpu_fit_and_reason(
    *,
    task: TaskRecord,
    machine_view: Mapping[str, Any],
    admission_role: str,
    gpu_limit_gpus: int | None,
    group_used_gpus: int,
    group_gpu_usage_known: bool = True,
    has_primary_demand: bool,
    is_observed_candidate: bool,
) -> tuple[str, str]:
    """Return ``(fit, reason)`` for one First-Fit ranked GPU Task."""
    if machine_view["freshness"] != "fresh" or machine_view["resource_freshness"] != "fresh":
        return "unknown", "machine_unavailable"
    if not machine_view.get("capacity_known", True):
        return "unknown", "unresolved"

    req = task.spec.requested_gpus
    visible_count = len(machine_view["visible_gpu_ids"])
    unreserved_count = len(machine_view["unreserved_gpu_ids"])
    usable_count = len(machine_view["usable_unreserved_gpu_ids"])

    # Permanent infeasibility checked BEFORE transient group_gpu_limit.
    if req > visible_count or not fits_worker_gpu_limit(req, gpu_limit_gpus):
        return "infeasible_width", "infeasible_width"

    if req > unreserved_count:
        fit = "needs_more_gpus"
    elif req > usable_count:
        fit = "external_vram_hold"
    else:
        fit = "fits"

    if admission_role == "borrow" and has_primary_demand:
        return fit, "borrow_waiting_primary"

    if gpu_limit_gpus is not None:
        if not fits_worker_gpu_limit(req, gpu_limit_gpus, used=group_used_gpus):
            return "needs_more_gpus", "group_gpu_limit"
        if not group_gpu_usage_known and not fits_worker_gpu_limit(
            req, gpu_limit_gpus, used=len(machine_view["reserved_gpu_ids"])
        ):
            return "unknown", "unresolved"

    if fit == "needs_more_gpus":
        return fit, "waiting_gpus"

    if fit == "external_vram_hold":
        return fit, "external_vram_hold"

    if is_observed_candidate:
        return "fits", "first_observed_candidate"
    return "fits", "queued"


_CPU_REASON_PRIORITY: dict[str, int] = {
    "first_observed_candidate": 0,
    "waiting_cpus": 1,
    "borrow_waiting_primary": 2,
    "queued": 3,
    "task_paused": 4,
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
    is_observed_candidate: bool,
) -> tuple[str, str]:
    if machine_view["freshness"] != "fresh":
        return "unknown", "machine_unavailable"
    cpu_lane = machine_view["cpu_lane"]
    req = task.spec.requested_cpus or 1
    if cpu_lane.get("observable"):
        cap = int(cpu_lane.get("capacity_slots") or 0)
        used = int(cpu_lane.get("reserved_slots") or 0)
        if req > cap:
            return "infeasible_width", "infeasible_width"
        fit = "fits" if req <= max(0, cap - used) else "needs_more_cpus"
    else:
        # Never infer remote CPU fit.
        fit = "unknown"
    if admission_role == "borrow" and has_primary_demand:
        return fit, "borrow_waiting_primary"
    if fit == "needs_more_cpus":
        return fit, "waiting_cpus"
    if is_observed_candidate:
        return fit, "first_observed_candidate"
    return fit, "queued"


def _is_submission_committed_budgeted(
    target_cfg: RootConfig,
    task: TaskRecord,
    budget: QueueObservationBudget,
) -> tuple[bool, bool]:
    """Return ``(is_committed, unresolved)`` strictly read-only."""
    op_id = task.submission_operation_id
    if not op_id:
        return True, False
    try:
        state = budget.read_submission_state_cached(target_cfg, op_id)
    except FileNotFoundError:
        return False, False
    except QueueBudgetExhausted:
        raise
    except (SubmissionControlUnavailable, OSError, RuntimeError, TypeError, ValueError, KeyError):
        return False, True
    return state == "committed", False


def _read_ready_v3_header_budgeted(
    shared_root: Path,
    budget: QueueObservationBudget,
) -> tuple[Mapping[str, Any] | None, bool, Mapping[str, Any], bool]:
    """Read ready_v3 state, dirty-marker presence, and owners catalog without writing."""
    state_path = ready_v3_state_path(shared_root)
    try:
        raw_state = budget.read_json_cached(state_path, max_single_bytes=65536, record_type="ready_v3_state")
    except FileNotFoundError:
        return None, False, {}, True
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        return None, False, {}, True

    body = raw_state.get("ready_v3")
    if (
        not isinstance(body, Mapping)
        or body.get("schema_version") != READY_V3_SCHEMA_VERSION
        or body.get("state") not in {"active", "dirty", "building", "rebuilding", "degraded"}
        or type(body.get("index_revision")) is not int
        or type(body.get("rebuild_generation")) is not int
    ):
        return None, False, {}, True

    has_dirty = False
    dirty_dir = ready_v3_dirty_dir(shared_root)
    if dirty_dir.is_dir():
        try:
            with os.scandir(dirty_dir) as entries:
                has_dirty = any(
                    entry.name.endswith(".json") and entry.is_file(follow_symlinks=False) for entry in entries
                )
        except OSError:
            return body, True, {}, True

    owners_path = ready_v3_owners_path(shared_root)
    try:
        owners_doc = budget.read_json_cached(owners_path, max_single_bytes=262144, record_type="ready_v3_owners")
    except FileNotFoundError:
        return body, has_dirty, {}, True
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        return body, has_dirty, {}, True

    owners_body = owners_doc.get("owners")
    entries_map = owners_body.get("entries") if isinstance(owners_body, Mapping) else None
    if not isinstance(entries_map, Mapping):
        return body, has_dirty, {}, True
    return body, has_dirty, entries_map, False


def _list_matching_buckets_budgeted(
    shared_root: Path,
    owners_entries: Mapping[str, Any],
    *,
    machine_name: str,
    lane: str,
    budget: QueueObservationBudget,
) -> tuple[list[MatchedBucket], bool]:
    """Discover populated ready_v3 buckets eligible for *machine_name* on *lane* under shared budget."""
    matched: list[MatchedBucket] = []
    incomplete = False
    for owner_key, owner_meta in sorted(owners_entries.items()):
        if not isinstance(owner_meta, Mapping):
            incomplete = True
            continue
        owner_type = owner_meta.get("owner_type")
        group_name: str | None = None
        if owner_type == "group":
            raw_group = owner_meta.get("group_name")
            if not isinstance(raw_group, str) or not raw_group:
                continue
            group_name = raw_group
        elif owner_type == "machine":
            if owner_meta.get("machine_name") != machine_name:
                continue
        elif owner_type != "standalone":
            continue

        manifest_path = ready_v3_owner_manifest_path(shared_root, owner_key)
        try:
            manifest_doc = budget.read_json_cached(
                manifest_path, max_single_bytes=262144, record_type="ready_v3_manifest"
            )
        except QueueBudgetExhausted:
            raise
        except (FileNotFoundError, OSError, TypeError, ValueError):
            incomplete = True
            continue

        manifest = manifest_doc.get("manifest")
        buckets = manifest.get("buckets") if isinstance(manifest, Mapping) else None
        if not isinstance(manifest, Mapping) or not isinstance(buckets, Mapping):
            incomplete = True
            continue
        if manifest.get("revision") != owner_meta.get("revision"):
            incomplete = True
            continue
        if not buckets:
            continue

        subsets_entries: Mapping[str, Any] | None = None
        for bname, bmeta in sorted(buckets.items()):
            if not isinstance(bmeta, Mapping) or bmeta.get("lane") != lane:
                continue
            try:
                width = int(bmeta["width"])
                revision = int(bmeta["revision"])
                page_count = int(bmeta["page_count"])
                entry_count = int(bmeta["entry_count"])
                elig = str(bmeta["eligibility_key"])
            except (KeyError, TypeError, ValueError):
                incomplete = True
                continue
            if page_count <= 0 or entry_count <= 0:
                continue
            if elig == "pool":
                if owner_type != "group":
                    continue
            elif elig.startswith("pin."):
                if elig[len("pin.") :] != machine_name:
                    continue
            elif elig.startswith("subset."):
                if subsets_entries is None:
                    subsets_path = ready_v3_owner_subsets_path(shared_root, owner_key)
                    try:
                        subsets_doc = budget.read_json_cached(
                            subsets_path, max_single_bytes=262144, record_type="ready_v3_subsets"
                        )
                        raw_sub = subsets_doc.get("subsets")
                        raw_entries = raw_sub.get("entries") if isinstance(raw_sub, Mapping) else None
                        if not isinstance(raw_entries, Mapping):
                            raise ValueError("subsets entries missing")
                        subsets_entries = raw_entries
                    except QueueBudgetExhausted:
                        raise
                    except (FileNotFoundError, OSError, TypeError, ValueError):
                        incomplete = True
                        break
                sid = elig[len("subset.") :]
                raw_machines = subsets_entries.get(sid)
                if not isinstance(raw_machines, list) or not all(isinstance(m, str) for m in raw_machines):
                    incomplete = True
                    continue
                if machine_name not in raw_machines:
                    continue
            else:
                continue

            raw_bounds = bmeta.get("page_bounds")
            parsed_bounds: list[tuple[int, str, int, str, int]] = []
            if isinstance(raw_bounds, list):
                try:
                    for pb in raw_bounds:
                        if isinstance(pb, Mapping):
                            parsed_bounds.append(
                                (
                                    int(pb["min_rank"]),
                                    str(pb["min_task_id"]),
                                    int(pb["max_rank"]),
                                    str(pb["max_task_id"]),
                                    int(pb["entry_count"]),
                                )
                            )
                except (KeyError, TypeError, ValueError):
                    incomplete = True
                    continue
            matched.append(
                MatchedBucket(
                    owner_key=owner_key,
                    bucket_name=bname,
                    bucket_key=f"{owner_key}/{bname}",
                    eligibility_key=elig,
                    lane=lane,
                    width=width,
                    revision=revision,
                    page_count=page_count,
                    entry_count=entry_count,
                    group_name=group_name,
                    page_bounds=tuple(parsed_bounds),
                )
            )
    return matched, incomplete


def _read_bucket_page_budgeted(
    shared_root: Path,
    bucket: MatchedBucket,
    page_index: int,
    budget: QueueObservationBudget,
) -> list[BucketEntry] | None:
    """Read and verify one ready_v3 bucket page strictly through QueueObservationBudget."""
    expected_rev = bucket.revision if bucket.revision > 0 else None
    path = ready_v3_bucket_page_path(
        shared_root,
        bucket.owner_key,
        bucket.bucket_name,
        page_index,
        revision=expected_rev,
    )
    try:
        doc = budget.read_json_cached(path, max_single_bytes=131072, record_type="ready_v3_page")
    except FileNotFoundError:
        if expected_rev is None:
            return None
        fallback = ready_v3_bucket_page_path(shared_root, bucket.owner_key, bucket.bucket_name, page_index)
        try:
            doc = budget.read_json_cached(fallback, max_single_bytes=131072, record_type="ready_v3_page")
        except FileNotFoundError:
            return None
        except QueueBudgetExhausted:
            raise
        except (OSError, TypeError, ValueError):
            return None
    except QueueBudgetExhausted:
        raise
    except (OSError, TypeError, ValueError):
        return None

    body = doc.get("page")
    if not isinstance(body, Mapping) or not isinstance(body.get("entries"), list):
        return None
    if body.get("bucket_key") != bucket.bucket_key or body.get("page_index") != page_index:
        return None
    if expected_rev is not None and body.get("revision") != expected_rev:
        return None
    try:
        entries = [BucketEntry.from_dict(item) for item in body["entries"] if isinstance(item, dict)]
    except (KeyError, TypeError, ValueError):
        return None
    if len(entries) != len(body["entries"]):
        return None
    if page_index < len(bucket.page_bounds) and len(entries) != bucket.page_bounds[page_index][4]:
        return None
    return entries


def _discover_paused_queued_tasks_budgeted(
    cfg: RootConfig,
    budget: QueueObservationBudget,
    *,
    group_filter: str | None = None,
) -> tuple[list[TaskRecord], bool]:
    """Discover single-Task paused queued Tasks with zero disk writes or lock acquisitions."""
    shared_root = cfg.shared_root
    target_cfg = RootConfig.from_canonical_paths(shared_root, cfg.project_root, cfg.machine_name, cfg.runtime_root)
    obs_state_path = shared_paths(shared_root)["indexes"] / "task-observation" / "state.json"
    candidate_ids: list[str] = []
    incomplete = False

    if obs_state_path.exists():
        try:
            obs_state = budget.read_json_cached(
                obs_state_path, max_single_bytes=65536, record_type="task_observation_state"
            )
            epoch = obs_state.get("generation") if obs_state.get("state") == "active" else None
            if isinstance(epoch, str) and epoch:
                epoch_path = events_root(cfg) / epoch
                snaps_path = epoch_path / "snapshots"
                streams_path = epoch_path / "streams"
                latest_snap_seq = 0
                latest_snap_file: Path | None = None
                if snaps_path.is_dir():
                    with os.scandir(snaps_path) as snap_entries:
                        for entry in snap_entries:
                            m = _SEQ_FILE_RE.fullmatch(entry.name)
                            if m and m.group(2) == "json" and entry.is_file(follow_symlinks=False):
                                seq = int(m.group(1))
                                if seq > latest_snap_seq:
                                    latest_snap_seq = seq
                                    latest_snap_file = snaps_path / entry.name

                # Pre-check total event-log bytes so historical logs never starve active queue budget.
                estimated_bytes = 0
                if latest_snap_file is not None:
                    estimated_bytes += latest_snap_file.lstat().st_size
                stream_files: list[tuple[str, int, Path]] = []
                if streams_path.is_dir():
                    with os.scandir(streams_path) as m_dirs:
                        for m_entry in sorted(m_dirs, key=lambda item: item.name):
                            if not m_entry.is_dir(follow_symlinks=False):
                                continue
                            with os.scandir(m_entry.path) as seg_entries:
                                for seg in sorted(seg_entries, key=lambda item: item.name):
                                    m = _SEQ_FILE_RE.fullmatch(seg.name)
                                    if m and m.group(2) == "jsonl" and seg.is_file(follow_symlinks=False):
                                        seg_path = Path(m_entry.path) / seg.name
                                        estimated_bytes += seg_path.lstat().st_size
                                        stream_files.append((m_entry.name, int(m.group(1)), seg_path))

                remaining_bytes = max(0, budget.max_total_bytes - budget.bytes_consumed)
                if estimated_bytes <= max(65536, remaining_bytes // 2):
                    # Replay rolled-back submissions + latest winner per (task_id, submission_op_id) in memory.
                    rolled_back: set[tuple[str, str]] = set()
                    permanent_deleted: set[str] = set()
                    sub_rows: dict[tuple[str, str], tuple[str, int, str | None, str | None]] = {}
                    hwm: dict[str, tuple[int, int]] = {}
                    if latest_snap_file is not None:
                        snap_doc = budget.read_json_cached(
                            latest_snap_file, max_single_bytes=1048576, record_type="task_events_snapshot"
                        )
                        raw_hwm = snap_doc.get("high_water_marks")
                        if isinstance(raw_hwm, Mapping):
                            for hm, pos in raw_hwm.items():
                                if isinstance(pos, Mapping):
                                    hwm[str(hm)] = (int(pos.get("segment_seq", 0)), int(pos.get("byte_offset", 0)))
                        raw_tasks = snap_doc.get("tasks")
                        if isinstance(raw_tasks, Mapping):
                            for tid, row in raw_tasks.items():
                                if not isinstance(row, Mapping):
                                    continue
                                sub_id = str(row.get("submission_operation_id") or "")
                                if row.get("permanent"):
                                    permanent_deleted.add(str(tid))
                                elif row.get("deleted"):
                                    rolled_back.add((str(tid), sub_id))
                                else:
                                    sub_rows[(str(tid), sub_id)] = (
                                        str(row.get("created_at") or ""),
                                        int(row.get("task_revision", 0)),
                                        row.get("phase") if isinstance(row.get("phase"), str) else None,
                                        row.get("group_name") if isinstance(row.get("group_name"), str) else None,
                                    )

                    for m_name, seq, seg_path in stream_files:
                        hwm_seq, hwm_off = hwm.get(m_name, (0, 0))
                        if seq < hwm_seq:
                            continue
                        raw_seg = budget.read_bytes_budgeted(
                            seg_path, max_single_bytes=1048576, record_type="task_events_segment"
                        )
                        start_off = hwm_off if seq == hwm_seq else 0
                        if start_off >= len(raw_seg):
                            continue
                        frames, _next_off, _trunc = decode_frames(raw_seg[start_off:], start_offset=start_off)
                        for _end_off, ev in frames:
                            tid = str(ev["task_id"])
                            if tid in permanent_deleted:
                                continue
                            sub_id = str(ev.get("submission_operation_id") or "")
                            if ev["op"] == "delete":
                                if ev.get("permanent"):
                                    permanent_deleted.add(tid)
                                    for key in [k for k in sub_rows if k[0] == tid]:
                                        sub_rows.pop(key, None)
                                else:
                                    rolled_back.add((tid, sub_id))
                                    sub_rows.pop((tid, sub_id), None)
                            else:
                                if (tid, sub_id) in rolled_back:
                                    continue
                                ev_rev = int(ev.get("task_revision", 0))
                                prev = sub_rows.get((tid, sub_id))
                                if prev is None or ev_rev >= prev[1]:
                                    sub_rows[(tid, sub_id)] = (
                                        str(ev.get("created_at") or ""),
                                        ev_rev,
                                        ev.get("phase") if isinstance(ev.get("phase"), str) else None,
                                        ev.get("group_name") if isinstance(ev.get("group_name"), str) else None,
                                    )

                    winners: dict[str, tuple[tuple[str, str], str | None, str | None]] = {}
                    for (tid, sub_id), (created_at, _rev, phase, grp) in sub_rows.items():
                        order_key = (created_at, sub_id)
                        cur_win = winners.get(tid)
                        if cur_win is None or order_key > cur_win[0]:
                            winners[tid] = (order_key, phase, grp)
                    for tid, (_ord, phase, grp) in sorted(winners.items()):
                        if phase == "queued" and (group_filter is None or grp == group_filter):
                            candidate_ids.append(tid)
        except QueueBudgetExhausted:
            incomplete = True
        except (EventLogCorruptionError, OSError, TypeError, ValueError, KeyError):
            incomplete = True
    else:
        tasks_dir = shared_paths(shared_root)["tasks"]
        if tasks_dir.is_dir():
            try:
                remaining_hydrations = max(0, budget.max_task_hydrations - budget.task_hydrations_consumed)
                with os.scandir(tasks_dir) as entries:
                    for entry in sorted(entries, key=lambda item: item.name):
                        if not entry.name.endswith(".json") or not entry.is_file(follow_symlinks=False):
                            continue
                        if len(candidate_ids) >= remaining_hydrations:
                            incomplete = True
                            break
                        candidate_ids.append(entry.name[:-5])
            except OSError:
                incomplete = True

    paused_tasks: list[TaskRecord] = []
    for tid in candidate_ids:
        try:
            task = budget.hydrate_task(shared_root, tid)
        except QueueBudgetExhausted:
            incomplete = True
            break
        if task is None or not task.is_ranked_queue or not task.is_paused or task.queue_rank is None:
            continue
        if task.state.get("projection") != "queued":
            continue
        if task.claim_control.get("active_claim") is not None:
            continue
        if task.control.get("cancellation_requested_at") is not None:
            continue
        try:
            committed, unresolved = _is_submission_committed_budgeted(target_cfg, task, budget)
        except QueueBudgetExhausted:
            incomplete = True
            break
        if unresolved:
            incomplete = True
            continue
        if not committed:
            continue
        paused_tasks.append(task)

    paused_tasks.sort(key=lambda item: (int(item.queue_rank or 0), item.task_id))
    return paused_tasks, incomplete


@dataclass(slots=True)
class _MergedBucketStream:
    bucket: MatchedBucket
    page_index: int = 0
    entries: list[BucketEntry] = field(default_factory=list)
    offset: int = 0
    loaded: bool = False


def _iter_ranked_lane_items_budgeted(
    shared_root: Path,
    matched_buckets: list[MatchedBucket],
    paused_tasks: list[TaskRecord],
    *,
    lane: str,
    budget: QueueObservationBudget,
) -> tuple[list[tuple[int, str, BucketEntry | None, TaskRecord | None]], bool]:
    """Merge matching ready_v3 bucket entries and paused Tasks in strict ``(queue_rank, task_id)`` order."""
    streams = [_MergedBucketStream(bucket=b) for b in matched_buckets if b.page_count > 0]
    # Heap items: (rank, task_id, kind, index, is_loaded)
    # kind == 0: ready_v3 bucket stream; kind == 1: pre-hydrated paused Task
    heap: list[tuple[int, str, int, int, bool]] = []
    incomplete = False

    def _push_stream(s_idx: int) -> None:
        nonlocal incomplete
        st = streams[s_idx]
        if st.page_index >= st.bucket.page_count:
            return
        if st.loaded and st.offset < len(st.entries):
            e = st.entries[st.offset]
            heapq.heappush(heap, (int(e.queue_rank), e.task_id, 0, s_idx, True))
            return
        if len(st.bucket.page_bounds) == st.bucket.page_count:
            pb = st.bucket.page_bounds[st.page_index]
            heapq.heappush(heap, (int(pb[0]), str(pb[1]), 0, s_idx, False))
            return
        try:
            loaded = _read_bucket_page_budgeted(shared_root, st.bucket, st.page_index, budget)
        except QueueBudgetExhausted:
            incomplete = True
            return
        if loaded is None:
            incomplete = True
            return
        st.entries = loaded
        st.offset = 0
        st.loaded = True
        if st.entries:
            e = st.entries[0]
            heapq.heappush(heap, (int(e.queue_rank), e.task_id, 0, s_idx, True))
        else:
            st.page_index += 1
            st.loaded = False
            _push_stream(s_idx)

    for idx in range(len(streams)):
        _push_stream(idx)
    lane_paused = [t for t in paused_tasks if (lane == "cpu") == t.spec.is_cpu_only and t.queue_rank is not None]
    for p_idx, p_task in enumerate(lane_paused):
        heapq.heappush(heap, (int(p_task.queue_rank or 0), p_task.task_id, 1, p_idx, True))

    merged: list[tuple[int, str, BucketEntry | None, TaskRecord | None]] = []
    hard_cap = max(128, budget.max_candidates_per_route * 4)
    while heap:
        try:
            budget.check_wall_time()
        except QueueBudgetExhausted:
            incomplete = True
            break
        rank, tid, kind, idx, is_loaded = heapq.heappop(heap)
        if kind == 1:
            merged.append((rank, tid, None, lane_paused[idx]))
        else:
            st = streams[idx]
            if not is_loaded:
                try:
                    loaded = _read_bucket_page_budgeted(shared_root, st.bucket, st.page_index, budget)
                except QueueBudgetExhausted:
                    incomplete = True
                    break
                if loaded is None:
                    incomplete = True
                    break
                st.entries = loaded
                st.offset = 0
                st.loaded = True
                if st.entries:
                    e = st.entries[0]
                    heapq.heappush(heap, (int(e.queue_rank), e.task_id, 0, idx, True))
                else:
                    st.page_index += 1
                    st.loaded = False
                    _push_stream(idx)
                continue
            entry = st.entries[st.offset]
            st.offset += 1
            merged.append((int(entry.queue_rank), entry.task_id, entry, None))
            if st.offset < len(st.entries):
                nxt = st.entries[st.offset]
                heapq.heappush(heap, (int(nxt.queue_rank), nxt.task_id, 0, idx, True))
            else:
                st.page_index += 1
                st.entries = []
                st.offset = 0
                st.loaded = False
                _push_stream(idx)
        if len(merged) >= hard_cap:
            if heap:
                incomplete = True
            break
    return merged, incomplete


def _observe_gather_for_machine(
    cfg: RootConfig,
    machine_view: dict[str, Any],
    group_gpu_usage: Mapping[str, int],
    *,
    group_gpu_usage_known: bool,
    budget: QueueObservationBudget,
) -> tuple[
    GatherSlotRecord | None,
    GatherPolicyDecision | None,
    MachineView | None,
    TaskRecord | None,
    int | None,
    Mapping[str, Any] | None,
    bool,
]:
    """Strictly read-only Gather slot observation and policy evaluation for one Machine."""
    machine_name = machine_view["machine_name"]
    target_cfg = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, machine_name, cfg.runtime_root)
    try:
        gather_slot = read_gather_slot(cfg.shared_root, machine_name)
    except (OSError, ValueError, TypeError, KeyError):
        if "gather_slot_corrupt" not in machine_view["warnings"]:
            machine_view["warnings"].append("gather_slot_corrupt")
        return None, None, None, None, None, None, True

    if gather_slot is None:
        return None, None, None, None, None, None, False

    ext = machine_view.get("external_vram")
    ext_policy = ext.get("policy") if isinstance(ext, Mapping) else None
    mv = MachineView(
        machine_name=machine_name,
        visible_gpus=tuple(machine_view["visible_gpu_ids"]),
        draining_gpus=tuple(machine_view["draining_gpu_ids"]),
        external_busy_gpus=tuple(machine_view.get("external_busy_gpu_ids") or ()),
        unreserved_gpu_capacity=len(machine_view["unreserved_gpu_ids"]),
        provisional_offer_deducted=False,
        group_gpu_usage=dict(group_gpu_usage),
        is_stale=(machine_view["freshness"] != "fresh" or machine_view["resource_freshness"] != "fresh"),
        external_vram_policy=ext_policy if isinstance(ext_policy, str) else None,
        capacity_known=bool(machine_view.get("capacity_known", True)),
        group_usage_known=group_gpu_usage_known,
        reserved_gpus=tuple(machine_view["reserved_gpu_ids"]),
    )

    authority_known = True
    target_structurally_infeasible = False
    incomplete = False
    target_task: TaskRecord | None = None
    target_group_record: Mapping[str, Any] | None = None
    target_gpu_limit: int | None = None

    if isinstance(ext, Mapping) and ext.get("policy") == "skip-busy" and ext.get("status") != "available":
        authority_known = False
        incomplete = True

    try:
        target_task = budget.hydrate_task(cfg.shared_root, gather_slot.task_id)
    except QueueBudgetExhausted:
        authority_known = False
        incomplete = True

    if target_task is None:
        authority_known = False
        incomplete = True
        if gather_slot.task_id in budget._corrupt_tasks and "unreadable_task_record" not in machine_view["warnings"]:
            machine_view["warnings"].append("unreadable_task_record")
    else:
        gather_overlay = target_task.gather_state
        if not isinstance(gather_overlay, Mapping) or not gather_slot.matches_overlay(gather_overlay):
            authority_known = False
            incomplete = True
            if "gather_overlay_mismatch" not in machine_view["warnings"]:
                machine_view["warnings"].append("gather_overlay_mismatch")
        if (
            target_task.state.get("projection") != "queued"
            or target_task.is_paused
            or target_task.control.get("cancellation_requested_at") is not None
            or target_task.control.get("cleanup_operation_id") is not None
            or target_task.control.get("cleanup_state") is not None
            or target_task.claim_control.get("active_claim") is not None
            or target_task.spec.is_cpu_only
            or not task_machine_matches(target_task, machine_name)
        ):
            target_structurally_infeasible = True

        try:
            sub_ok, sub_unres = _is_submission_committed_budgeted(target_cfg, target_task, budget)
        except QueueBudgetExhausted:
            sub_ok, sub_unres = False, True
        if sub_unres:
            authority_known = False
            incomplete = True
        elif not sub_ok:
            target_structurally_infeasible = True

        try:
            target_group_record, target_gpu_limit, role_match, group_paused, group_unres = _check_group_for_machine(
                cfg.shared_root, target_task, machine_name, "primary", budget
            )
        except QueueBudgetExhausted:
            target_group_record, target_gpu_limit, role_match, group_paused, group_unres = (
                None,
                None,
                False,
                False,
                True,
            )
        if group_unres:
            authority_known = False
            incomplete = True
        elif not role_match or group_paused:
            target_structurally_infeasible = True

        try:
            gate = budget.dependency_gate_cached(target_cfg, target_task)
        except QueueBudgetExhausted:
            gate = DependencyGate("pending", ())
        if gate.state == "pending":
            authority_known = False
            incomplete = True
        elif gate.state == "invalid":
            authority_known = False
            incomplete = True
            if "invalid_dependency_gate" not in machine_view["warnings"]:
                machine_view["warnings"].append("invalid_dependency_gate")
        elif gate.state != "ready":
            target_structurally_infeasible = True

    grp_used = group_gpu_usage.get(gather_slot.group_name, 0) if gather_slot.group_name else 0
    decision = evaluate_gather_policy(
        mv,
        requested_gpus=gather_slot.requested_gpus,
        group_gpu_usage=grp_used,
        group_gpu_limit=target_gpu_limit,
        target_task_id=gather_slot.task_id,
        target_structurally_infeasible=target_structurally_infeasible,
        authority_known=authority_known,
    )
    machine_view["gather"] = {
        "target_machine": gather_slot.machine_name,
        "task_id": gather_slot.task_id,
        "gather_id": gather_slot.gather_id,
        "generation": gather_slot.generation,
        "slot_state": gather_slot.state,
        "state": decision.state,
        "requested_gpus": decision.requested_gpus,
        "usable_unreserved_gpus": decision.u_usable,
        "group_name": gather_slot.group_name,
        "task_name": target_task.name if target_task is not None else None,
        "queue_rank": target_task.queue_rank if target_task is not None else None,
        "has_other_project_reservations": any(
            s.get("state") in {"reserved_other_project", "reserved_unattributed"} for s in machine_view["gpu_slots"]
        ),
    }
    return gather_slot, decision, mv, target_task, target_gpu_limit, target_group_record, incomplete


def _gather_target_fit_and_reason(
    decision: GatherPolicyDecision,
    *,
    can_be_first_obs: bool,
) -> tuple[str, str]:
    if decision.state == "runnable":
        return "fits", ("first_observed_candidate" if can_be_first_obs else "queued")
    if decision.state == "accumulating":
        return "needs_more_gpus", "waiting_gpus"
    if decision.state == "local_quota_draining":
        return "needs_more_gpus", "group_gpu_limit"
    if decision.state == "external_vram_suspended":
        return "external_vram_hold", "external_vram_hold"
    if decision.state == "permanently_infeasible":
        return "infeasible_width", "infeasible_width"
    return "unknown", "unresolved"


def _scan_machine_queues(
    cfg: RootConfig,
    machine_view: dict[str, Any],
    group_gpu_usage: Mapping[str, int],
    *,
    group_gpu_usage_known: bool = True,
    ready_v3_state: Mapping[str, Any] | None,
    ready_v3_has_dirty: bool,
    ready_v3_owners: Mapping[str, Any],
    ready_v3_corrupt: bool,
    paused_tasks: list[TaskRecord],
    all_machines: list[str],
    group_filter: str | None,
    budget: QueueObservationBudget,
    dependency_waiting_map: dict[str, dict[str, Any]],
    cpu_waiting_map: dict[str, dict[str, Any]],
) -> bool:
    """Scan ready_v3 buckets + paused Tasks for one Machine M in ``(queue_rank, task_id)`` First-Fit order."""
    machine_name = machine_view["machine_name"]
    target_cfg = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, machine_name, cfg.runtime_root)

    if ready_v3_corrupt or ready_v3_state is None:
        if "ready_index_unavailable" not in machine_view["warnings"]:
            machine_view["warnings"].append("ready_index_unavailable")
        return True

    incomplete = False
    if ready_v3_has_dirty:
        incomplete = True
        if "ready_v3_dirty" not in machine_view["warnings"]:
            machine_view["warnings"].append("ready_v3_dirty")
    if ready_v3_state.get("state") != "active":
        if "ready_index_inactive" not in machine_view["warnings"]:
            machine_view["warnings"].append("ready_index_inactive")
        return True

    (
        gather_slot,
        gather_decision,
        gather_mv,
        gather_target_task,
        gather_target_gpu_limit,
        gather_target_group_record,
        gather_incomplete,
    ) = _observe_gather_for_machine(
        cfg,
        machine_view,
        group_gpu_usage,
        group_gpu_usage_known=group_gpu_usage_known,
        budget=budget,
    )
    if gather_incomplete:
        incomplete = True

    primary_demand_by_lane: dict[str, bool] = {"gpu": False, "cpu": False}
    if gather_decision is not None and gather_primary_demand_state(gather_decision) in {
        "runnable_now",
        "waiting_for_aggregation",
        "unresolved",
    }:
        primary_demand_by_lane["gpu"] = True
    seen_waiting_task_ids: set[str] = set()
    seen_external_blocker_ids: set[str] = set()
    found_filtered_group_candidate: dict[str, bool] = {"gpu": False, "cpu": False}

    def dep_scanner(task: TaskRecord) -> DependencyGate:
        return budget.dependency_gate_cached(target_cfg, task)

    for lane in ("gpu", "cpu"):
        try:
            matched_buckets, bucket_inc = _list_matching_buckets_budgeted(
                cfg.shared_root,
                ready_v3_owners,
                machine_name=machine_name,
                lane=lane,
                budget=budget,
            )
        except QueueBudgetExhausted:
            return True
        if bucket_inc:
            incomplete = True
            if "ready_index_unavailable" not in machine_view["warnings"]:
                machine_view["warnings"].append("ready_index_unavailable")

        for b in matched_buckets:
            machine_view["matched_buckets"].append(
                {
                    "bucket_key": b.bucket_key,
                    "lane": b.lane,
                    "width": b.width,
                    "revision": b.revision,
                    "entry_count": b.entry_count,
                }
            )

        merged_items, merge_inc = _iter_ranked_lane_items_budgeted(
            cfg.shared_root,
            matched_buckets,
            paused_tasks,
            lane=lane,
            budget=budget,
        )
        if merge_inc:
            incomplete = True

        for admission_role in ("primary", "borrow"):
            route_candidates = 0
            seen_in_pass: set[str] = set()
            for _rank, tid, bucket_entry, pre_task in merged_items:
                if tid in seen_in_pass:
                    continue
                seen_in_pass.add(tid)

                if pre_task is not None:
                    task = pre_task
                else:
                    assert bucket_entry is not None
                    try:
                        hydrated = budget.hydrate_task(cfg.shared_root, bucket_entry.task_id)
                    except QueueBudgetExhausted:
                        incomplete = True
                        break
                    if hydrated is None:
                        if bucket_entry.task_id in budget._corrupt_tasks:
                            incomplete = True
                            if "unreadable_task_record" not in machine_view["warnings"]:
                                machine_view["warnings"].append("unreadable_task_record")
                        continue
                    if not hydrated.is_ranked_queue or hydrated.ready_generation != bucket_entry.ready_gen:
                        continue
                    if (
                        hydrated.state.get("projection") != "queued"
                        or hydrated.claim_control.get("active_claim") is not None
                        or hydrated.control.get("cancellation_requested_at") is not None
                        or hydrated.is_paused
                    ):
                        continue
                    task = hydrated

                if (lane == "cpu") != task.spec.is_cpu_only:
                    continue
                if not task_machine_matches(task, machine_name):
                    continue

                try:
                    sub_committed, sub_unresolved = _is_submission_committed_budgeted(target_cfg, task, budget)
                except QueueBudgetExhausted:
                    incomplete = True
                    break
                if not sub_unresolved and not sub_committed:
                    continue

                # Check Group membership, active worker state, and admission_role.
                group_record, gpu_limit, role_match, group_paused, group_unresolved = _check_group_for_machine(
                    cfg.shared_root, task, machine_name, admission_role, budget
                )
                if not group_unresolved and not role_match:
                    continue

                # Evaluate dependency gate.
                try:
                    gate = dep_scanner(task)
                except QueueBudgetExhausted:
                    incomplete = True
                    break

                if gate.state in {"waiting", "blocked"}:
                    if group_filter is None or task.group_name == group_filter:
                        if task.task_id not in dependency_waiting_map:
                            unmet = [item["task_id"] for item in gate.reasons if "task_id" in item]
                            dependency_waiting_map[task.task_id] = {
                                "task_id": task.task_id,
                                "name": task.name,
                                "group_name": task.group_name,
                                "queue_rank": task.queue_rank,
                                "paused": task.is_paused,
                                "placement": base_placement(task).to_dict(),
                                "requested_gpus": task.spec.requested_gpus if not task.spec.is_cpu_only else 0,
                                "requested_cpus": (task.spec.requested_cpus or 1) if task.spec.is_cpu_only else 0,
                                "unmet_dependency_ids": unmet or list(task.depends_on_task_ids),
                            }
                    continue
                if gate.state == "invalid":
                    incomplete = True
                    if "invalid_dependency_gate" not in machine_view["warnings"]:
                        machine_view["warnings"].append("invalid_dependency_gate")
                    if group_filter is None or task.group_name == group_filter:
                        if task.task_id not in dependency_waiting_map:
                            unmet = [item["task_id"] for item in gate.reasons if "task_id" in item]
                            dependency_waiting_map[task.task_id] = {
                                "task_id": task.task_id,
                                "name": task.name,
                                "group_name": task.group_name,
                                "queue_rank": task.queue_rank,
                                "paused": task.is_paused,
                                "placement": base_placement(task).to_dict(),
                                "requested_gpus": task.spec.requested_gpus if not task.spec.is_cpu_only else 0,
                                "requested_cpus": (task.spec.requested_cpus or 1) if task.spec.is_cpu_only else 0,
                                "unmet_dependency_ids": unmet or list(task.depends_on_task_ids),
                                "dependency_state": "invalid",
                                "invalid_reasons": list(gate.reasons),
                            }
                    continue

                if task.task_id in seen_waiting_task_ids:
                    continue

                grp_used = group_gpu_usage.get(task.group_name, 0) if task.group_name else 0
                held_by_task_id: str | None = None
                is_gather_target = False
                if task.is_paused:
                    fit = "unknown"
                    reason = "task_paused"
                elif group_paused:
                    fit = "unknown"
                    reason = "group_paused"
                elif gate.state == "pending":
                    incomplete = True
                    fit = "unknown"
                    reason = "dependency_pending"
                elif sub_unresolved or group_unresolved:
                    incomplete = True
                    if admission_role == "primary":
                        primary_demand_by_lane[lane] = True
                    fit = "unknown"
                    reason = "unresolved"
                elif lane == "gpu":
                    is_gather_target = (
                        gather_slot is not None and admission_role == "primary" and task.task_id == gather_slot.task_id
                    )
                    if is_gather_target and gather_decision is not None:
                        can_be_first_obs = machine_view["observed_candidates"]["gpu"] is None
                        fit, reason = _gather_target_fit_and_reason(gather_decision, can_be_first_obs=can_be_first_obs)
                    else:
                        can_be_first_obs = machine_view["observed_candidates"]["gpu"] is None and not (
                            gather_decision is not None and gather_decision.target_runnable
                        )
                        fit, reason = _classify_gpu_fit_and_reason(
                            task=task,
                            machine_view=machine_view,
                            admission_role=admission_role,
                            gpu_limit_gpus=gpu_limit,
                            group_used_gpus=grp_used,
                            group_gpu_usage_known=group_gpu_usage_known,
                            has_primary_demand=primary_demand_by_lane["gpu"],
                            is_observed_candidate=can_be_first_obs,
                        )
                        if (
                            gather_decision is not None
                            and fit == "fits"
                            and reason in {"first_observed_candidate", "queued"}
                        ):
                            comp = evaluate_gather_competitor_admission(
                                gather_decision,
                                competitor_gpus=task.spec.requested_gpus,
                                same_group=(gather_slot is not None and task.group_name == gather_slot.group_name),
                                machine_view=gather_mv,
                                competitor_task_id=task.task_id,
                            )
                            if not comp.allowed:
                                if comp.reason == "held_by_gather":
                                    reason = "held_by_gather"
                                    held_by_task_id = comp.held_by_task_id
                                else:
                                    fit = "unknown"
                                    reason = "unresolved"
                    if admission_role == "primary" and (
                        (fit == "fits" and reason in {"first_observed_candidate", "queued"}) or reason == "unresolved"
                    ):
                        primary_demand_by_lane["gpu"] = True
                    if reason == "first_observed_candidate":
                        machine_view["observed_candidates"]["gpu"] = {
                            "task_id": task.task_id,
                            "queue_rank": task.queue_rank,
                            "selection_scope": "project",
                            "fit": fit,
                            "admission": "unverified",
                            "reason": reason,
                        }
                else:
                    can_be_first_obs = machine_view["observed_candidates"]["cpu"] is None
                    fit, reason = _classify_cpu_fit_and_reason(
                        task=task,
                        machine_view=machine_view,
                        admission_role=admission_role,
                        has_primary_demand=primary_demand_by_lane["cpu"],
                        is_observed_candidate=can_be_first_obs,
                    )
                    if admission_role == "primary" and (
                        (fit == "fits" and reason in {"first_observed_candidate", "queued"}) or reason == "unresolved"
                    ):
                        primary_demand_by_lane["cpu"] = True
                    if reason == "first_observed_candidate":
                        machine_view["observed_candidates"]["cpu"] = {
                            "task_id": task.task_id,
                            "queue_rank": task.queue_rank,
                            "selection_scope": "project",
                            "fit": fit,
                            "admission": "unverified",
                            "reason": reason,
                        }

                # Honest --group G filtering: surface higher-rank external candidates ahead of G.
                if group_filter is not None and task.group_name != group_filter:
                    if (
                        not found_filtered_group_candidate[lane]
                        and task.task_id not in seen_external_blocker_ids
                        and reason not in {"group_paused", "task_paused", "infeasible_width"}
                    ):
                        seen_external_blocker_ids.add(task.task_id)
                        machine_view["external_blockers"].append(
                            {
                                "task_id": task.task_id,
                                "group_name": task.group_name,
                                "queue_rank": task.queue_rank,
                                "lane": lane,
                                "requested_gpus": task.spec.requested_gpus if lane == "gpu" else 0,
                                "reason": reason,
                            }
                        )
                    continue

                if group_filter is not None and task.group_name == group_filter:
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
                placement_dict = base_placement(task).to_dict()
                eligible = _eligible_machines_for_task(task, group_record, all_machines)
                is_shared = len(eligible) > 1
                entry: dict[str, Any] = {
                    "task_id": task.task_id,
                    "name": task.name,
                    "group_name": task.group_name,
                    "lane": lane,
                    "requested_gpus": task.spec.requested_gpus if lane == "gpu" else 0,
                    "requested_cpus": (task.spec.requested_cpus or 1) if lane == "cpu" else 0,
                    "queue_rank": task.queue_rank,
                    "paused": task.is_paused,
                    "placement": placement_dict,
                    "admission_role": admission_role,
                    "shared": is_shared,
                    "eligible_machines": eligible or [machine_name],
                    "selection_scope": "project",
                    "fit": fit,
                    "admission": "unverified",
                    "reason": reason,
                    "blocked_by_task_id": None,
                }
                if reason == "group_gpu_limit" and gpu_limit is not None:
                    entry["group_used_gpus"] = grp_used
                    entry["gpu_limit_gpus"] = gpu_limit
                if held_by_task_id is not None:
                    entry["held_by_task_id"] = held_by_task_id
                if is_gather_target:
                    entry["is_gather_target"] = True
                if (
                    lane == "gpu"
                    and admission_role == "primary"
                    and reason in {"waiting_gpus", "group_gpu_limit"}
                    and gather_slot is None
                    and "gather_slot_corrupt" not in machine_view["warnings"]
                    and task.gather_state is None
                    and task.gather_target is None
                    and not task.is_paused
                    and not group_paused
                    and gate.state == "ready"
                    and bool(task.submission_operation_id)
                    and sub_committed
                    and not sub_unresolved
                    and not group_unresolved
                    and machine_view["freshness"] == "fresh"
                    and machine_view["resource_freshness"] == "fresh"
                    and machine_view.get("capacity_known", True)
                ):
                    try:
                        cleanup_pending = _cleanup_pending(cfg, task)
                    except (OSError, ValueError, TypeError):
                        cleanup_pending = True
                    try:
                        group_cancelled = group_record is not None and has_active_cancellation(
                            cfg, task, {"group": dict(group_record)}
                        )
                    except (OSError, ValueError, TypeError):
                        group_cancelled = True
                    ext_info = machine_view.get("external_vram")
                    ext_ok = (
                        not cleanup_pending
                        and not group_cancelled
                        and not (
                            isinstance(ext_info, Mapping)
                            and ext_info.get("policy") == "skip-busy"
                            and ext_info.get("status") != "available"
                        )
                    )
                    if ext_ok:
                        vis_set = set(machine_view["visible_gpu_ids"])
                        drn_set = set(machine_view["draining_gpu_ids"])
                        busy_set = (
                            set(machine_view.get("external_busy_gpu_ids") or ())
                            if isinstance(ext_info, Mapping) and ext_info.get("policy") in (None, "skip-busy")
                            else set()
                        )
                        req_g = task.spec.requested_gpus
                        if (
                            req_g <= len(vis_set - drn_set)
                            and req_g <= len(vis_set - drn_set - busy_set)
                            and fits_worker_gpu_limit(req_g, gpu_limit)
                        ):
                            entry["gather_hint_eligible"] = True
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
                            "queue_rank": task.queue_rank,
                            "paused": task.is_paused,
                            "placement": placement_dict,
                            "requested_cpus": task.spec.requested_cpus or 1,
                            "eligible_machines": eligible or [machine_name],
                            "reason": reason,
                        }

    if (
        gather_slot is not None
        and gather_decision is not None
        and gather_target_task is not None
        and not gather_target_task.spec.is_cpu_only
        and gather_slot.task_id not in seen_waiting_task_ids
        and (group_filter is None or gather_target_task.group_name == group_filter)
    ):
        can_be_first_obs = machine_view["observed_candidates"]["gpu"] is None
        g_fit, g_reason = _gather_target_fit_and_reason(gather_decision, can_be_first_obs=can_be_first_obs)
        if g_reason == "first_observed_candidate":
            machine_view["observed_candidates"]["gpu"] = {
                "task_id": gather_target_task.task_id,
                "queue_rank": gather_target_task.queue_rank,
                "selection_scope": "project",
                "fit": g_fit,
                "admission": "unverified",
                "reason": g_reason,
            }
        eligible = _eligible_machines_for_task(gather_target_task, gather_target_group_record, all_machines)
        g_entry: dict[str, Any] = {
            "task_id": gather_target_task.task_id,
            "name": gather_target_task.name,
            "group_name": gather_target_task.group_name,
            "lane": "gpu",
            "requested_gpus": gather_target_task.spec.requested_gpus,
            "requested_cpus": 0,
            "queue_rank": gather_target_task.queue_rank,
            "paused": gather_target_task.is_paused,
            "placement": base_placement(gather_target_task).to_dict(),
            "admission_role": "primary",
            "shared": len(eligible) > 1,
            "eligible_machines": eligible or [machine_name],
            "selection_scope": "project",
            "fit": g_fit,
            "admission": "unverified",
            "reason": g_reason,
            "blocked_by_task_id": None,
            "is_gather_target": True,
        }
        if g_reason == "group_gpu_limit" and gather_target_gpu_limit is not None:
            g_entry["group_used_gpus"] = gather_decision.group_gpu_usage
            g_entry["gpu_limit_gpus"] = gather_target_gpu_limit
        machine_view["waiting_candidates"].append(g_entry)

    machine_view["waiting_candidates"].sort(
        key=lambda item: (
            0 if item.get("admission_role") == "primary" else 1,
            int(item["queue_rank"]) if type(item.get("queue_rank")) is int else 0,
            str(item.get("task_id") or ""),
        )
    )
    return incomplete


def _check_group_for_machine(
    shared_root: Path,
    task: TaskRecord,
    machine_name: str,
    admission_role: str,
    budget: QueueObservationBudget,
) -> tuple[Mapping[str, Any] | None, int | None, bool, bool, bool]:
    """Return ``(group_record, gpu_limit_gpus, role_matches, group_paused, unresolved)``."""
    if task.group_name is None:
        return None, None, admission_role == "primary", False, False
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
        return None, None, False, False, True
    group_record = group_doc.get("group")
    if not isinstance(group_record, Mapping):
        return None, None, False, False, True
    worker_set = group_record.get("worker_set")
    if not isinstance(worker_set, Mapping):
        return group_record, None, False, False, True
    worker = worker_set.get(machine_name)
    if not isinstance(worker, Mapping) or worker.get("state") != "active":
        return group_record, None, False, False, False
    role = worker.get("scheduling_role", "primary")
    gpu_limit = worker.get("gpu_limit_gpus")
    if gpu_limit is not None and type(gpu_limit) is not int:
        return group_record, None, False, False, True
    group_paused = group_record.get("dispatch_state") == "paused"
    return group_record, gpu_limit, role == admission_role, group_paused, False


def _build_shared_pools(machines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate deduplicated shared candidate pools across Machines in ``(queue_rank, task_id)`` order."""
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
                    "queue_rank": cand.get("queue_rank"),
                    "paused": bool(cand.get("paused")),
                    "placement": cand.get("placement"),
                    "requested_gpus": cand["requested_gpus"],
                    "requested_cpus": cand["requested_cpus"],
                }
            )
    result: list[dict[str, Any]] = []
    for (eligible, role), tasks in sorted(pools.items()):
        tasks.sort(
            key=lambda item: (int(item["queue_rank"]) if type(item.get("queue_rank")) is int else 0, item["task_id"])
        )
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
    cfg: RootConfig | None = None,
    now_dt: datetime | None = None,
    allow_gather_hint: bool = False,
) -> list[str]:
    project_args = f" -p {shlex.quote(explicit_project)}" if explicit_project else ""
    actions: list[str] = []

    if allow_gather_hint and cfg is not None:
        active_gather_task_ids = {
            str(m["gather"]["task_id"])
            for m in machines
            if isinstance(m.get("gather"), Mapping) and m["gather"].get("task_id")
        }
        cap_cache: dict[str, bool] = {}
        for machine in machines:
            m_name = str(machine.get("machine_name") or "")
            if not m_name or machine.get("gather") is not None:
                continue
            for cand in machine["waiting_candidates"]:
                if not cand.get("gather_hint_eligible"):
                    continue
                tid = str(cand.get("task_id") or "")
                if not tid or tid in active_gather_task_ids:
                    continue
                if m_name not in cap_cache:
                    cap_cache[m_name] = validate_gather_target_capability(cfg, m_name, now_utc=now_dt).eligible
                if cap_cache[m_name]:
                    actions.append(f"qexp task gather {shlex.quote(tid)} --worker {shlex.quote(m_name)}{project_args}")
                    break
            if actions:
                break

    # Prioritize obstructed or paused candidates for `qexp why`.
    if not actions:
        for machine in machines:
            for cand in machine["waiting_candidates"]:
                if cand.get("reason") in {
                    "waiting_gpus",
                    "held_by_gather",
                    "external_vram_hold",
                    "infeasible_width",
                    "group_gpu_limit",
                    "group_paused",
                    "task_paused",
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
    """Build one bounded, strictly zero-side-effect ranked queue view payload."""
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

    try:
        skew_allowance = _read_skew_allowance_budgeted(cfg.shared_root, active_budget)
    except QueueBudgetExhausted:
        skew_allowance = _MAX_HEARTBEAT_FUTURE_SKEW_SECONDS
        partial = True

    ready_v3_state: Mapping[str, Any] | None = None
    ready_v3_has_dirty = False
    ready_v3_owners: Mapping[str, Any] = {}
    ready_v3_corrupt = False
    try:
        ready_v3_state, ready_v3_has_dirty, ready_v3_owners, ready_v3_corrupt = _read_ready_v3_header_budgeted(
            cfg.shared_root, active_budget
        )
    except QueueBudgetExhausted:
        partial = True

    if ready_v3_state is None or ready_v3_corrupt or ready_v3_has_dirty or ready_v3_state.get("state") != "active":
        partial = True

    paused_tasks: list[TaskRecord] = []
    if ready_v3_state is not None and not ready_v3_corrupt and ready_v3_state.get("state") == "active":
        paused_tasks, paused_inc = _discover_paused_queued_tasks_budgeted(cfg, active_budget, group_filter=None)
        if paused_inc:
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
                skew_allowance=skew_allowance,
            )
            scan_partial = _scan_machine_queues(
                cfg,
                machine_view,
                group_gpu_usage,
                group_gpu_usage_known=group_gpu_usage_known,
                ready_v3_state=ready_v3_state,
                ready_v3_has_dirty=ready_v3_has_dirty,
                ready_v3_owners=ready_v3_owners,
                ready_v3_corrupt=ready_v3_corrupt,
                paused_tasks=paused_tasks,
                all_machines=all_registered,
                group_filter=group,
                budget=active_budget,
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
    dependency_waiting = sorted(
        dependency_waiting_map.values(),
        key=lambda item: (int(item["queue_rank"]) if type(item.get("queue_rank")) is int else 0, item["task_id"]),
    )
    cpu_waiting = sorted(
        cpu_waiting_map.values(),
        key=lambda item: (int(item["queue_rank"]) if type(item.get("queue_rank")) is int else 0, item["task_id"]),
    )

    # Deduplicated summary aggregation.
    unique_queued_task_ids: set[str] = set()
    unique_paused_task_ids: set[str] = set()
    stale_machine_count = 0
    visible_gpus = 0
    reserved_visible_gpus = 0
    draining_gpus = 0
    unreserved_gpus = 0
    unknown_gpus = 0

    for machine in machines:
        for cand in machine["waiting_candidates"]:
            unique_queued_task_ids.add(cand["task_id"])
            if cand.get("paused") is True:
                unique_paused_task_ids.add(cand["task_id"])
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
        if cpu_item.get("paused") is True:
            unique_paused_task_ids.add(cpu_item["task_id"])

    for dep_item in dependency_waiting:
        unique_queued_task_ids.add(dep_item["task_id"])
        if dep_item.get("paused") is True:
            unique_paused_task_ids.add(dep_item["task_id"])

    summary = {
        "machine_count": len(machines),
        "stale_machine_count": stale_machine_count,
        "visible_gpus": visible_gpus,
        "reserved_visible_gpus": reserved_visible_gpus,
        "draining_gpus": draining_gpus,
        "unreserved_gpus": unreserved_gpus,
        "unknown_gpus": unknown_gpus,
        "queued_tasks": len(unique_queued_task_ids),
        "paused_tasks": len(unique_paused_task_ids),
        "dependency_waiting_tasks": len(dependency_waiting),
    }

    allow_gather_hint = (
        not partial
        and ready_v3_state is not None
        and not ready_v3_corrupt
        and not ready_v3_has_dirty
        and ready_v3_state.get("state") == "active"
    )
    next_actions = _build_next_actions(
        machines,
        dependency_waiting,
        explicit_project=explicit_project,
        cfg=cfg,
        now_dt=now_dt,
        allow_gather_hint=allow_gather_hint,
    )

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
    "SCHEDULING_MODEL",
    "SCHEMA_VERSION",
    "QueueBudgetExhausted",
    "QueueFilterError",
    "QueueObservationBudget",
    "build_queue_view",
]
