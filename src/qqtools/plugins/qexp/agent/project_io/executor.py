"""Machine-local bounded executor for typed Project I/O requests."""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import socket
import stat
import subprocess
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, TypeVar

from ...runtime.locks import exclusive
from ...runtime.paths import machine_project_paths, machine_runtime_paths
from ...runtime.records import utc_now, validate_identifier
from ...runtime.resources.reservations import (
    ReservationIdentity,
    classify_exact_reservation,
    classify_executor_offer,
    release_executor_offer,
)
from ...runtime.store import atomic_replace, read_json_bytes_limited, read_json_limited, require_json_size
from ...runtime.work_budget import RuntimeDiagnostics
from ..group_service_transport import GroupServiceRequestSpec
from .pool import ProjectIOWorker, ProjectIOWorkerPool
from .protocol import (
    IDLE_DECISION_GUARD_PROJECT_ID,
    PROJECT_IO_CAPACITY,
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_MAX_RESOLVED_BYTES,
    PROJECT_IO_MAX_RESOLVED_RECORDS,
    PROJECT_IO_OPERATIONS,
    PROJECT_IO_OVERDUE_SECONDS,
    PROJECT_IO_PROTOCOL_VERSION,
    PROJECT_IO_STOP_GRACE_SECONDS,
    PROJECT_IO_SUPPORTED_HANG_LIMIT,
    ProjectIOEpoch,
    ProjectIOProcess,
    ProjectIORequest,
    ProjectIOResult,
    authority_terminal_transition_digest,
)
from .protocol.scheduler import OPERATIONS as SCHEDULER_WORK_OPERATIONS
from .scheduling.stalls import ScanStalls
from .transport import (
    _PROCESS_ABSENT,
    _PROCESS_LIVE,
    _PROCESS_UNVERIFIED,
    ProjectIOProtocolError,
    _process_start_time_ticks,
    _resolve_runtime_id,
    inspect_process_identity,
)

_RECORD_ID = re.compile(r"^[0-9a-f]{32}$")
_RECORD_NAME = re.compile(r"([0-9a-f]{32})\.json")
_ATOMIC_TEMP_SUFFIX = re.compile(r"[a-z0-9_]{8}")
_RESOLVED_NAME = re.compile(r"^(\d{20})-([0-9a-f]{32})\.json$")
_WORKER_ACK_SECONDS = 2.0
_START_IDENTITY_SECONDS = 1.0
_EVENT_ID = re.compile(r"^(?:[0-9a-f]{16}|[0-9a-f]{32})$")
_SHA256_DIGEST = re.compile(r"^[0-9a-f]{64}$")

# Every typed operation has one explicit recovery policy when a positively
# absent worker published no result. Keep this partition exhaustive so adding
# a protocol operation cannot silently retain a dead process record forever.
_OUTCOME_UNKNOWN_ON_WORKER_EXIT = frozenset(
    {
        "upgrade_service",
        "submission_control_service",
        "observation_service",
        "group_service_advance",
        "progress_projection",
        "recovery_source_hold",
        "recovery_admission",
        "recovery_source_release",
        "recovery_group_authority",
        "recovery_capture_transition",
        "scheduler_claim",
        "scheduler_launch_authorize",
        "scheduler_reservation_reconcile",
        "scheduler_ready_index_build",
        "maintenance_descriptor_advance",
        "maintenance_flush_event",
        "machine_snapshot_publish",
        "registration_renew",
        "activation_consumer_register",
        "activation_consumer_ack",
        "activation_consumer_retire",
        "scheduling_readiness_publish",
        "authority_orphan_recovery",
        "authority_termination_commit",
        "authority_terminal_publish",
        "authority_running_publish",
    }
)
_RETRYABLE_ON_WORKER_EXIT = frozenset(
    {
        "validate_binding",
        "group_service_probe",
        "legacy_capture_read",
        "legacy_capture_scan",
        "scheduler_observe",
        "scheduler_primary_probe",
        "scheduler_verify_primary_emptiness",
        "scheduler_quiescence_probe",
        "scheduler_due_offer",  # QQTOOLS-COMPAT-0037: non-mutating worker no-op
        "idle_job_probe",
        "idle_decision_guard",
        "activation_observe",
        "authority_service",
        "authority_renewal",
        "authority_terminal_observe",
    }
)
_REPLAYABLE_REQUEST_OPERATION_KINDS = frozenset({"group_service_advance"})
if (
    _OUTCOME_UNKNOWN_ON_WORKER_EXIT & _RETRYABLE_ON_WORKER_EXIT
    or _OUTCOME_UNKNOWN_ON_WORKER_EXIT | _RETRYABLE_ON_WORKER_EXIT != PROJECT_IO_OPERATIONS
):
    raise RuntimeError("Project I/O worker-exit recovery policy must partition every operation.")

# QQTOOLS-COMPAT-0037: Prior-incarnation v1.4.6 operation kinds tolerated during restart recovery.
_LEGACY_V146_OPERATIONS = frozenset(
    {
        "scheduler_cursor_commit",
        "scheduler_observe",
        "scheduler_claim",
        "scheduler_primary_probe",
        "scheduler_verify_primary_emptiness",
        "scheduler_quiescence_probe",
        "idle_job_probe",
        "scheduler_due_offer",
    }
)


def _request_digest(request: ProjectIORequest) -> str:
    encoded = json.dumps(
        request.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _durable_unlink(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    _fsync_directory(path.parent)


_LiveRecord = TypeVar("_LiveRecord", ProjectIORequest, ProjectIOProcess, ProjectIOResult)


@lru_cache(maxsize=3 * PROJECT_IO_CAPACITY)
def _decode_live_record(record_class: type[_LiveRecord], encoded: bytes) -> _LiveRecord:
    """Reuse immutable protocol objects only for byte-identical live evidence."""
    return record_class.from_dict(json.loads(encoded.decode("utf-8")))


class ProjectIOExecutor:
    """Controller and bounded durable store for one MachineRuntime."""

    def __init__(self, runtime: object, *, runtime_id: str | None = None) -> None:
        self.runtime = runtime
        root_value = getattr(runtime, "root", runtime)
        self.root = Path(root_value).expanduser().resolve()
        self.paths = machine_runtime_paths(self.root)
        self.runtime_id = runtime_id or _resolve_runtime_id(self.root)
        self.scan_stalls = ScanStalls()
        self.start_diagnostics = RuntimeDiagnostics()
        self._pool = ProjectIOWorkerPool(self.paths["project_io_lock"].parent)
        self._children: dict[str, subprocess.Popen[bytes]] = {}
        self._reconciliation_unknown = False
        self._idle_guard_response: tuple[str, float] | None = None
        self._published_guard_response: tuple[str, float] | None = None
        self._turn_tracker: Any = None

    def attach_turn_tracker(self, tracker: Any) -> None:
        """Attach a controller-owned write-through turn tracker."""
        self._turn_tracker = tracker

    def _notify_tracker_prepared(self, request: ProjectIORequest) -> None:
        if self._turn_tracker is not None:
            self._turn_tracker.on_prepared(request)

    def _notify_tracker_started(self, request: ProjectIORequest, *, active_request_ids: Any = None) -> None:
        if self._turn_tracker is not None:
            self._turn_tracker.on_started(request, active_request_ids=active_request_ids)

    def _notify_tracker_resolved(self, request_id: str, request: ProjectIORequest) -> None:
        if self._turn_tracker is not None:
            self._turn_tracker.on_resolved(request_id, request)

    def _notify_tracker_invalidated(self, reason: str) -> None:
        if self._turn_tracker is not None:
            self._turn_tracker.invalidate(reason)

    def has_external_turn_change(
        self,
        expected_epoch: str,
        *,
        tracked_requests: Mapping[str, ProjectIORequest] | None = None,
        snapshot_overdue_count: int = 0,
    ) -> bool:
        """Return whether epoch rotation, worker socket EOF, or hang transition occurred."""
        if self._reconciliation_unknown:
            return True
        try:
            epoch = self._load_epoch(missing_ok=True)
        except (OSError, RuntimeError, ValueError, TypeError, ProjectIOProtocolError):
            return True
        if epoch is None or not epoch.active or epoch.executor_epoch != expected_epoch:
            return True
        now_monotonic = time.monotonic()
        for worker in self._pool.workers:
            if worker.request_id is None:
                continue
            if worker.closed or worker.child.poll() is not None:
                return True
            if worker.ack_deadline is not None and now_monotonic >= worker.ack_deadline:
                return True
            if worker.acknowledged(worker.request_id, peek=True) is False:
                return True
        for child in self._children.values():
            if child.poll() is not None:
                return True
        if snapshot_overdue_count == 0 and tracked_requests:
            now_wall = time.time()
            for request in tracked_requests.values():
                if request.operation_kind == "idle_decision_guard":
                    continue
                if now_wall - _timestamp_seconds(request.prepared_at) > PROJECT_IO_OVERDUE_SECONDS:
                    return True
        return False

    def _ensure_layout(self) -> None:
        ensure_layout = getattr(self.runtime, "ensure_layout", None)
        if callable(ensure_layout):
            ensure_layout(create_identity=False)
        else:
            for name in (
                "project_io_root",
                "project_io_requests",
                "project_io_results",
                "project_io_processes",
                "project_io_resolved",
            ):
                self.paths[name].mkdir(parents=True, exist_ok=True)
            self.paths["project_io_lock"].parent.mkdir(parents=True, exist_ok=True)

    def _record_path(self, lane: str, request_id: str) -> Path:
        if not _RECORD_ID.fullmatch(request_id):
            raise ValueError("request_id must be a lowercase 32-character hexadecimal ID.")
        return self.paths[f"project_io_{lane}"] / f"{request_id}.json"

    def _retire_worker_process(self, request_id: str, pid: int) -> None:
        from ...runtime.worker_lock_wait import clear_worker_wait

        clear_worker_wait(self.paths, request_id, pid)
        _durable_unlink(self._record_path("processes", request_id))

    def _read_record(self, path: Path, record_type: str) -> dict[str, Any]:
        self._validate_local_path(path, must_exist=True)
        return read_json_limited(path, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type=record_type)

    def _validate_local_path(self, path: Path, *, must_exist: bool) -> bool:
        try:
            relative = path.relative_to(self.paths["project_io_root"])
        except ValueError as exc:
            raise ProjectIOProtocolError("executor evidence path escaped its fixed root.") from exc
        if not relative.parts or ".." in relative.parts:
            raise ProjectIOProtocolError("executor evidence path escaped its fixed root.")
        directory = self.paths["project_io_root"]
        for part in relative.parts[:-1]:
            try:
                metadata = directory.stat(follow_symlinks=False)
            except FileNotFoundError:
                if must_exist:
                    raise
                return False
            if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
                raise ProjectIOProtocolError("executor evidence directory is not a locally owned real directory.")
            directory = directory / part
        try:
            parent_metadata = path.parent.stat(follow_symlinks=False)
        except FileNotFoundError:
            if must_exist:
                raise
            return False
        if not stat.S_ISDIR(parent_metadata.st_mode) or parent_metadata.st_uid != os.geteuid():
            raise ProjectIOProtocolError("executor evidence parent is not a locally owned real directory.")
        try:
            metadata = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            if must_exist:
                raise
            return False
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid() or metadata.st_nlink != 1:
            raise ProjectIOProtocolError("executor evidence is not a locally owned regular file.")
        return True

    def _write_record(self, path: Path, value: dict[str, Any], record_type: str) -> None:
        require_json_size(value, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type=record_type)
        result = atomic_replace(path, value)
        if result is None:
            raise OSError(f"durability could not be established for {record_type}.")

    def _load_epoch(self, *, missing_ok: bool = False) -> ProjectIOEpoch | None:
        path = self.paths["project_io_epoch"]
        try:
            value = self._read_record(path, "project_io_epoch")
        except FileNotFoundError:
            if missing_ok:
                return None
            raise ProjectIOProtocolError("executor epoch record is missing.") from None
        epoch = ProjectIOEpoch.from_dict(value)
        if epoch.runtime_id != self.runtime_id:
            raise ProjectIOProtocolError("executor epoch belongs to a foreign runtime identity.")
        return epoch

    def _read_live_record(
        self, lane: str, request_id: str, record_type: str, record_class: type[_LiveRecord]
    ) -> _LiveRecord:
        path = self._record_path(lane, request_id)
        self._validate_local_path(path, must_exist=True)
        encoded = read_json_bytes_limited(path, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type=record_type)
        return _decode_live_record(record_class, encoded)

    def _load_request(self, request_id: str) -> ProjectIORequest:
        request = self._read_live_record("requests", request_id, "project_io_request", ProjectIORequest)
        if request.request_id != request_id or request.runtime_id != self.runtime_id:
            raise ProjectIOProtocolError("request record identity does not match its local runtime path.")
        return request

    def _load_process(self, request_id: str) -> ProjectIOProcess:
        process = self._read_live_record("processes", request_id, "project_io_process", ProjectIOProcess)
        if process.request.request_id != request_id or process.request.runtime_id != self.runtime_id:
            raise ProjectIOProtocolError("process record identity does not match its local runtime path.")
        return process

    def _load_result(self, request_id: str) -> ProjectIOResult:
        result = self._read_live_record("results", request_id, "project_io_result", ProjectIOResult)
        if result.request.request_id != request_id or result.request.runtime_id != self.runtime_id:
            raise ProjectIOProtocolError("result record identity does not match its local runtime path.")
        return result

    def _skip_atomic_temporary(
        self,
        entry: os.DirEntry[str],
        record_name: re.Pattern[str],
        *,
        discard: bool,
    ) -> bool:
        """Exclude uncommitted store temporaries, reclaiming them only under the write lock."""
        if not entry.name.startswith("."):
            return False
        target, _separator, suffix = entry.name[1:].rpartition(".")
        if record_name.fullmatch(target) is None or _ATOMIC_TEMP_SUFFIX.fullmatch(suffix) is None:
            return False
        path = Path(entry.path)
        # All executor record publishers hold project_io_lock through replacement.
        # A locked scan can reclaim leftovers; an unlocked status read must leave
        # a live writer's temporary alone, including one renamed during the scan.
        if self._validate_local_path(path, must_exist=False) and discard:
            _durable_unlink(path)
        return True

    def _directory_ids(
        self,
        lane: str,
        *,
        limit: int = PROJECT_IO_CAPACITY,
        discard_temporaries: bool = False,
    ) -> tuple[list[str], bool]:
        directory = self.paths[f"project_io_{lane}"]
        try:
            metadata = directory.stat(follow_symlinks=False)
        except FileNotFoundError:
            return [], False
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
            raise ProjectIOProtocolError(f"executor {lane} path is not a locally owned real directory.")
        names: list[str] = []
        too_many = False
        with os.scandir(directory) as entries:
            for entry in entries:
                if self._skip_atomic_temporary(entry, _RECORD_NAME, discard=discard_temporaries):
                    continue
                if len(names) >= limit:
                    too_many = True
                    break
                if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise ProjectIOProtocolError(f"executor {lane} contains a non-regular record.")
                match = _RECORD_NAME.fullmatch(entry.name)
                if match is None:
                    raise ProjectIOProtocolError(f"executor {lane} contains an invalid record filename.")
                names.append(match.group(1))
        return names, too_many

    def _scan_records(
        self,
        *,
        discard_temporaries: bool = False,
    ) -> tuple[dict[str, ProjectIORequest], dict[str, ProjectIOProcess], dict[str, ProjectIOResult]]:
        request_ids, requests_overflow = self._directory_ids(
            "requests", limit=PROJECT_IO_CAPACITY + 1, discard_temporaries=discard_temporaries
        )
        process_ids, processes_overflow = self._directory_ids(
            "processes", limit=PROJECT_IO_CAPACITY + 1, discard_temporaries=discard_temporaries
        )
        result_ids, results_overflow = self._directory_ids(
            "results", limit=PROJECT_IO_CAPACITY + 1, discard_temporaries=discard_temporaries
        )
        all_ids = set(request_ids) | set(process_ids) | set(result_ids)
        if requests_overflow or processes_overflow or results_overflow or len(all_ids) > PROJECT_IO_CAPACITY:
            raise ProjectIOProtocolError("executor has more than four unresolved request identities.")
        requests = {request_id: self._load_request(request_id) for request_id in request_ids}
        processes = {request_id: self._load_process(request_id) for request_id in process_ids}
        results = {request_id: self._load_result(request_id) for request_id in result_ids}
        if set(processes) - set(requests) or set(results) - set(requests):
            raise ProjectIOProtocolError("executor evidence has a missing linked request.")
        for request_id, process in processes.items():
            if process.request != requests[request_id]:
                raise ProjectIOProtocolError("process record does not repeat its exact request identity.")
        for request_id, result in results.items():
            if result.request != requests[request_id]:
                raise ProjectIOProtocolError("result record does not repeat its exact request identity.")
        return requests, processes, results

    def _sequence_from_history(self) -> int:
        directory = self.paths["project_io_resolved"]
        try:
            metadata = directory.stat(follow_symlinks=False)
        except FileNotFoundError:
            return 0
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
            raise ProjectIOProtocolError("executor resolved path is not a locally owned real directory.")
        records: list[tuple[int, Path, int]] = []
        with os.scandir(directory) as entries:
            for entry in entries:
                if self._skip_atomic_temporary(entry, _RESOLVED_NAME, discard=True):
                    continue
                if len(records) >= PROJECT_IO_MAX_RESOLVED_RECORDS + 1:
                    raise ProjectIOProtocolError("resolved history exceeds its bounded record limit.")
                match = _RESOLVED_NAME.fullmatch(entry.name)
                if match is None or entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise ProjectIOProtocolError("resolved history contains invalid local evidence.")
                info = entry.stat(follow_symlinks=False)
                if info.st_uid != os.geteuid() or info.st_nlink != 1:
                    raise ProjectIOProtocolError("resolved history contains foreign file ownership.")
                records.append((int(match.group(1)), directory / entry.name, info.st_size))
        return max((sequence for sequence, _path, _size in records), default=0)

    def _next_epoch(
        self,
        *,
        executor_epoch: str | None = None,
        active: bool,
        sequence: int | None = None,
    ) -> ProjectIOEpoch:
        if sequence is None:
            try:
                sequence = self._load_epoch().completion_sequence
            except (FileNotFoundError, ProjectIOProtocolError, OSError, ValueError, TypeError):
                sequence = self._sequence_from_history()
            sequence = max(sequence, self._sequence_from_history())
        return ProjectIOEpoch(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=self.runtime_id,
            executor_epoch=executor_epoch or uuid.uuid4().hex,
            active=active,
            created_at=utc_now(),
            completion_sequence=sequence,
        )

    def begin_epoch(self) -> str:
        """Durably fence prior work, publish a fresh epoch, then reconcile evidence."""
        self._ensure_layout()
        with exclusive(self.paths["project_io_lock"]):
            try:
                sequence = self._load_epoch().completion_sequence
            except (FileNotFoundError, ProjectIOProtocolError, OSError, ValueError, TypeError):
                sequence = self._sequence_from_history()
            epoch = self._next_epoch(active=True, sequence=sequence)
            self._write_record(self.paths["project_io_epoch"], epoch.to_dict(), "project_io_epoch")
            self._close_pool()
            self._notify_tracker_invalidated("executor_epoch_changed")
            try:
                _, processes, _ = self._reconcile_locked(epoch=epoch)
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
                self._reconciliation_unknown = True
            else:
                try:
                    self._pool.spawn(self.root, epoch.executor_epoch, self.start_diagnostics)
                except OSError:
                    # The first request can retry an unavailable prewarm.
                    pass
            return epoch.executor_epoch

    def prepare_validate_binding(
        self,
        binding: object,
        registry_revision: int,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one read-only binding validation request within fixed limits."""
        machine_name = getattr(binding, "machine_name", None)
        registration_generation = getattr(binding, "registration_generation", None)
        if registration_generation is None:
            raise ValueError("validate_binding requires a registration_generation.")
        return self._prepare_request(
            binding,
            registry_revision,
            "validate_binding",
            {"machine_name": machine_name},
            source_revisions=source_revisions,
        )

    @staticmethod
    def _merge_capacity_evidence(params: dict[str, Any], capacity_evidence: Mapping[str, Any] | None) -> None:
        if not capacity_evidence:
            return
        from .protocol.quiescence import OPTIONAL_CAPACITY_FIELDS

        for key, value in capacity_evidence.items():
            if key in OPTIONAL_CAPACITY_FIELDS and value is not None:
                params[key] = list(value) if isinstance(value, (list, tuple, set, frozenset)) else value

    def prepare_scheduler_observe(
        self,
        binding: object,
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        cursor_namespace: str | None = None,
        source_revisions: Mapping[str, object] | None = None,
        free_capacity: int | None = None,
        group_gpu_usage: Mapping[str, int] | None = None,
        ranked_continuation: Mapping[str, Any] | None = None,
        capacity_evidence: Mapping[str, Any] | None = None,
    ) -> ProjectIORequest:
        """Persist one bounded read-only scheduling observation request."""
        params: dict[str, Any] = {
            "machine_name": getattr(binding, "machine_name", None),
            "lane": lane,
            "admission_role": admission_role,
        }
        if cursor_namespace is not None:
            params["cursor_namespace"] = cursor_namespace
        if free_capacity is not None:
            params["free_capacity"] = int(free_capacity)
        if group_gpu_usage is not None:
            params["group_gpu_usage"] = dict(group_gpu_usage)
        if ranked_continuation is not None:
            params["ranked_continuation"] = dict(ranked_continuation)
        self._merge_capacity_evidence(params, capacity_evidence)
        return self._prepare_request(
            binding,
            registry_revision,
            "scheduler_observe",
            params,
            source_revisions=source_revisions,
        )

    def prepare_scheduler_quiescence_probe(
        self,
        binding: object,
        registry_revision: int,
        *,
        probe_state: Mapping[str, Any],
        capacity_evidence: Mapping[str, Any] | None = None,
    ) -> ProjectIORequest:
        """Persist a read-only full-route scheduler retirement continuation."""
        params: dict[str, Any] = {"machine_name": getattr(binding, "machine_name", None), "probe_state": probe_state}
        self._merge_capacity_evidence(params, capacity_evidence)
        return self._prepare_request(
            binding,
            registry_revision,
            "scheduler_quiescence_probe",
            params,
            source_revisions=None,
        )

    def prepare_idle_job_probe(
        self,
        binding: object,
        registry_revision: int,
        *,
        probe_state: Mapping[str, Any],
        gpu_capacity: int,
        cpu_capacity: int,
        capacity_evidence: Mapping[str, Any] | None = None,
    ) -> ProjectIORequest:
        """Persist one read-only demand census continuation for Idle Job admission."""
        params: dict[str, Any] = {
            "machine_name": getattr(binding, "machine_name", None),
            "probe_state": probe_state,
            "gpu_capacity": gpu_capacity,
            "cpu_capacity": cpu_capacity,
        }
        self._merge_capacity_evidence(params, capacity_evidence)
        return self._prepare_request(
            binding,
            registry_revision,
            "idle_job_probe",
            params,
            source_revisions=None,
        )

    def prepare_idle_decision_guard(self, registry_revision: int) -> ProjectIORequest:
        """Persist a machine-scoped guard session for one exact registry revision."""
        return self._prepare_request(None, registry_revision, "idle_decision_guard", {}, source_revisions=None)

    def prepare_scheduler_verify_primary_emptiness(
        self,
        anchor_binding: object,
        registry_revision: int,
        *,
        lane: str,
        round_id: str,
        targets: list[dict[str, Any]],
    ) -> ProjectIORequest:
        """Persist one batched read-only primary-emptiness witness verification across P Projects."""
        return self._prepare_request(
            anchor_binding,
            registry_revision,
            "scheduler_verify_primary_emptiness",
            {
                "lane": lane,
                "round_id": round_id,
                "targets": targets,
            },
            source_revisions=None,
        )

    def prepare_scheduler_primary_probe(
        self,
        binding: object,
        registry_revision: int,
        *,
        lane: str,
        round_id: str,
        phase: str,
        capacity_digest: str,
        visible_capacity: int,
        free_capacity: int,
        group_gpu_usage: Mapping[str, int],
        probe_state: Mapping[str, Any] | None = None,
        capacity_evidence: Mapping[str, Any] | None = None,
    ) -> ProjectIORequest:
        """Persist an independent read-only primary-demand continuation."""
        params: dict[str, Any] = {
            "machine_name": getattr(binding, "machine_name", None),
            "lane": lane,
            "round_id": round_id,
            "phase": phase,
            "capacity_digest": capacity_digest,
            "visible_capacity": visible_capacity,
            "free_capacity": free_capacity,
            "group_gpu_usage": group_gpu_usage,
            "probe_state": probe_state,
        }
        self._merge_capacity_evidence(params, capacity_evidence)
        return self._prepare_request(
            binding,
            registry_revision,
            "scheduler_primary_probe",
            params,
            source_revisions=None,
        )

    def prepare_scheduler_claim(
        self,
        binding: object,
        registry_revision: int,
        *,
        lane: str,
        admission_role: str,
        candidate: Mapping[str, Any],
        offer: Mapping[str, Any],
        cursor: Mapping[str, Any] | None = None,
        request_id: str,
        source_revisions: Mapping[str, object] | None = None,
        group_gpu_usage: Mapping[str, int] | None = None,
        capacity_evidence: Mapping[str, Any] | None = None,
    ) -> ProjectIORequest:
        """Persist one exact shared claim request for a preallocated local offer."""
        if cursor is not None:
            raise ValueError("ranked scheduler_claim must not supply a legacy cursor.")
        reservation_record = {
            "reservation_id": offer.get("reservation_id"),
            "acquisition_id": offer.get("acquisition_id"),
            "project_id": offer.get("project_id"),
            "shared_root": offer.get("shared_root"),
            "task_id": offer.get("task_id"),
            "attempt_id": offer.get("attempt_id"),
            "fencing_token": offer.get("fencing_token"),
            "gpu_ids": offer.get("gpu_ids") if offer.get("lane") == "gpu" else None,
            "cpu_slots": offer.get("cpu_slots") if offer.get("lane") == "cpu" else None,
            "executor_owner": {
                "executor_epoch": offer.get("executor_epoch"),
                "request_id": offer.get("request_id"),
                "registration_generation": offer.get("registration_generation"),
            },
        }
        identity = ReservationIdentity.from_record(reservation_record)
        if offer.get("offer_id") != identity.reservation_id:
            raise ProjectIOProtocolError("claim offer ID differs from its reservation identity.")
        if classify_executor_offer(self.runtime.root, identity) != "matching_provisional":
            raise ProjectIOProtocolError("claim offer is not the exact live provisional reservation.")
        params: dict[str, Any] = {
            "machine_name": getattr(binding, "machine_name", None),
            "lane": lane,
            "admission_role": admission_role,
            "candidate": candidate,
            "offer": offer,
        }
        if group_gpu_usage is not None:
            params["group_gpu_usage"] = dict(group_gpu_usage)
        self._merge_capacity_evidence(params, capacity_evidence)
        return self._prepare_request(
            binding,
            registry_revision,
            "scheduler_claim",
            params,
            source_revisions=source_revisions,
            request_id=request_id,
            provisional_offer_id=offer.get("offer_id"),
        )

    def prepare_scheduler_launch_authorize(
        self,
        binding: object,
        registry_revision: int,
        *,
        claim_identity: Mapping[str, Any],
        reservation_identity: ReservationIdentity,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one exact launch-authorization request for an active local reservation."""
        if not isinstance(reservation_identity, ReservationIdentity):
            raise ValueError("launch authorization requires an exact ReservationIdentity.")
        claim_fields = {"task_id", "attempt_id", "attempt_number", "fencing_token", "reservation_id"}
        if not isinstance(claim_identity, Mapping) or set(claim_identity) != claim_fields:
            raise ValueError("launch authorization claim identity has missing or unknown fields.")
        claim = dict(claim_identity)
        shared_root = getattr(binding, "shared_root", None)
        canonical_shared_root = str(shared_root) if shared_root is not None else None
        if (
            reservation_identity.reservation_id != claim["reservation_id"]
            or reservation_identity.task_id != claim["task_id"]
            or reservation_identity.attempt_id != claim["attempt_id"]
            or reservation_identity.fencing_token != claim["fencing_token"]
            or reservation_identity.project_id != getattr(binding, "project_id", None)
            or reservation_identity.shared_root != canonical_shared_root
            or reservation_identity.registration_generation
            not in {None, getattr(binding, "registration_generation", None)}
        ):
            raise ProjectIOProtocolError(
                "launch authorization reservation does not match its claim and current binding identity."
            )
        try:
            offer_state = classify_exact_reservation(self.runtime.root, reservation_identity)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectIOProtocolError("launch authorization reservation could not be validated locally.") from exc
        if offer_state != "matching_active":
            raise ProjectIOProtocolError("launch authorization requires the exact active local reservation.")
        return self._prepare_request(
            binding,
            registry_revision,
            "scheduler_launch_authorize",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "claim_identity": claim,
            },
            source_revisions=source_revisions,
            provisional_offer_id=reservation_identity.reservation_id,
        )

    def prepare_scheduler_reservation_reconcile(
        self,
        binding: object,
        registry_revision: int,
        *,
        reservation_identity: ReservationIdentity,
    ) -> ProjectIORequest:
        """Persist one exact reconciliation request for an active reservation."""
        if not isinstance(reservation_identity, ReservationIdentity):
            raise ValueError("reservation reconciliation requires an exact ReservationIdentity.")
        shared_root = str(getattr(binding, "shared_root", None))
        if (
            reservation_identity.project_id != getattr(binding, "project_id", None)
            or reservation_identity.shared_root != shared_root
        ):
            raise ProjectIOProtocolError("reservation reconciliation identity differs from its binding.")
        try:
            state = classify_exact_reservation(self.runtime.root, reservation_identity)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectIOProtocolError("reservation reconciliation could not validate local identity.") from exc
        if state not in {"matching_active", "matching_release_pair"}:
            raise ProjectIOProtocolError("reservation reconciliation requires the exact active local reservation.")
        identity = {
            "reservation_id": reservation_identity.reservation_id,
            "acquisition_id": reservation_identity.acquisition_id,
            "project_id": reservation_identity.project_id,
            "task_id": reservation_identity.task_id,
            "attempt_id": reservation_identity.attempt_id,
            "fencing_token": reservation_identity.fencing_token,
            "gpu_ids": list(reservation_identity.gpu_ids) if reservation_identity.cpu_slots is None else None,
            "cpu_slots": reservation_identity.cpu_slots,
            "shared_root": reservation_identity.shared_root,
            "registration_generation": reservation_identity.registration_generation,
            "executor_epoch": reservation_identity.executor_epoch,
            "executor_request_id": reservation_identity.executor_request_id,
        }
        return self._prepare_request(
            binding,
            registry_revision,
            "scheduler_reservation_reconcile",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "reservation_identity": identity,
            },
            source_revisions={},
        )

    def prepare_scheduler_ready_index_build(
        self,
        binding: object,
        registry_revision: int,
    ) -> ProjectIORequest:
        """Persist one bounded ready-index build request."""
        if getattr(binding, "enabled", None) is not True:
            raise ProjectIOProtocolError("ready-index build requires an enabled current binding.")
        if getattr(binding, "runtime_instance_id", None) != self.runtime_id:
            raise ProjectIOProtocolError("ready-index build binding belongs to a different runtime.")
        binding_runtime_root = getattr(binding, "runtime_root", None)
        if not isinstance(binding_runtime_root, str) or Path(binding_runtime_root).expanduser().resolve() != self.root:
            raise ProjectIOProtocolError("ready-index build binding has a different runtime root.")
        return self._prepare_request(
            binding,
            registry_revision,
            "scheduler_ready_index_build",
            {"machine_name": getattr(binding, "machine_name", None)},
            source_revisions={},
        )

    def prepare_maintenance_descriptor_advance(
        self,
        binding: object,
        registry_revision: int,
    ) -> ProjectIORequest:
        """Persist one bounded Project maintenance-descriptor advancement request."""
        if getattr(binding, "enabled", None) is not True:
            raise ProjectIOProtocolError("descriptor maintenance requires an enabled current binding.")
        if getattr(binding, "runtime_instance_id", None) != self.runtime_id:
            raise ProjectIOProtocolError("descriptor maintenance binding belongs to a different runtime.")
        binding_runtime_root = getattr(binding, "runtime_root", None)
        if not isinstance(binding_runtime_root, str) or Path(binding_runtime_root).expanduser().resolve() != self.root:
            raise ProjectIOProtocolError("descriptor maintenance binding has a different runtime root.")
        return self._prepare_request(
            binding,
            registry_revision,
            "maintenance_descriptor_advance",
            {"machine_name": getattr(binding, "machine_name", None)},
            source_revisions={},
        )

    def prepare_maintenance_flush_event(
        self,
        binding: object,
        registry_revision: int,
        *,
        bucket: str,
        filename: str,
        event_id: str,
        sha256: str,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist a digest-bound request for one current binding-local event."""
        project_id = getattr(binding, "project_id", None)
        if getattr(binding, "enabled", None) is not True:
            raise ProjectIOProtocolError("maintenance event flush requires an enabled current binding.")
        if getattr(binding, "runtime_instance_id", None) != self.runtime_id:
            raise ProjectIOProtocolError("maintenance event flush binding belongs to a different runtime.")
        binding_runtime_root = getattr(binding, "runtime_root", None)
        if not isinstance(binding_runtime_root, str) or Path(binding_runtime_root).expanduser().resolve() != self.root:
            raise ProjectIOProtocolError("maintenance event flush binding has a different runtime root.")
        registration_generation = getattr(binding, "registration_generation", None)
        if registration_generation is None:
            raise ValueError("maintenance event flush requires a registration_generation.")
        try:
            validate_identifier(bucket, "bucket")
            validate_identifier(project_id, "project_id")
        except ValueError as exc:
            raise ValueError("maintenance event flush identity is invalid.") from exc
        if bucket in {".", ".."} or not isinstance(event_id, str) or not _EVENT_ID.fullmatch(event_id):
            raise ValueError("maintenance event flush event identity is invalid.")
        if filename != f"{event_id}.json":
            raise ValueError("maintenance event flush filename must match event_id.")
        if not isinstance(sha256, str) or not _SHA256_DIGEST.fullmatch(sha256):
            raise ValueError("maintenance event flush sha256 must be a lowercase 64-character digest.")

        self._validate_project_event_source(project_id, bucket, filename, sha256)
        return self._prepare_request(
            binding,
            registry_revision,
            "maintenance_flush_event",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "bucket": bucket,
                "filename": filename,
                "event_id": event_id,
                "sha256": sha256,
            },
            source_revisions=source_revisions,
        )

    def prepare_machine_snapshot_publish(
        self,
        binding: object,
        registry_revision: int,
        *,
        instance_id: str,
        pid: int | None,
        visible_gpu_ids: list[int],
        reserved_gpu_ids: list[int],
        reservation_summaries: list[dict[str, Any]],
        heartbeat_interval_seconds: int | float,
        started_at: str,
        gpu_policy: Mapping[str, Any],
        stop_reason: str | None = None,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one bounded advisory snapshot for an exact enabled binding."""
        if getattr(binding, "enabled", None) is not True:
            raise ProjectIOProtocolError("machine snapshot publication requires an enabled binding.")
        if getattr(binding, "runtime_instance_id", None) != self.runtime_id:
            raise ProjectIOProtocolError("machine snapshot binding belongs to a different runtime.")
        binding_runtime_root = getattr(binding, "runtime_root", None)
        if not isinstance(binding_runtime_root, str) or Path(binding_runtime_root).expanduser().resolve() != self.root:
            raise ProjectIOProtocolError("machine snapshot binding has a different runtime root.")
        if getattr(binding, "registration_generation", None) is None:
            raise ValueError("machine snapshot publication requires a registration_generation.")
        snapshot_at = utc_now()
        return self._prepare_request(
            binding,
            registry_revision,
            "machine_snapshot_publish",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "instance_id": instance_id,
                "pid": pid,
                "visible_gpu_ids": visible_gpu_ids,
                "reserved_gpu_ids": reserved_gpu_ids,
                "reservation_summaries": reservation_summaries,
                "heartbeat_interval_seconds": heartbeat_interval_seconds,
                "started_at": started_at,
                "snapshot_at": snapshot_at,
                "gpu_policy": gpu_policy,
                "stop_reason": stop_reason,
            },
            source_revisions=source_revisions,
        )

    def prepare_registration_renew(
        self,
        binding: object,
        registry_revision: int,
        *,
        renewal_horizon_seconds: int | float,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one exact current-binding registration renewal request."""
        if getattr(binding, "enabled", None) is not True:
            raise ProjectIOProtocolError("registration renewal requires an enabled binding.")
        if getattr(binding, "runtime_instance_id", None) != self.runtime_id:
            raise ProjectIOProtocolError("registration renewal binding belongs to a different runtime.")
        binding_runtime_root = getattr(binding, "runtime_root", None)
        if not isinstance(binding_runtime_root, str) or Path(binding_runtime_root).expanduser().resolve() != self.root:
            raise ProjectIOProtocolError("registration renewal binding has a different runtime root.")
        if getattr(binding, "registration_generation", None) is None:
            raise ValueError("registration renewal requires a registration_generation.")
        return self._prepare_request(
            binding,
            registry_revision,
            "registration_renew",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "renewal_horizon_seconds": renewal_horizon_seconds,
            },
            source_revisions=source_revisions,
        )

    def prepare_upgrade_service(self, binding: object, registry_revision: int) -> ProjectIORequest:
        """Persist one journal-backed discovery and bounded upgrade slice."""
        return self._prepare_request(
            binding,
            registry_revision,
            "upgrade_service",
            {"machine_name": getattr(binding, "machine_name", None)},
            source_revisions=None,
        )

    def prepare_submission_control_service(
        self,
        binding: object,
        registry_revision: int,
        *,
        continuation: Mapping[str, Any],
    ) -> ProjectIORequest:
        """Persist one resumable, shared-only Submission proof repair slice."""
        return self._prepare_request(
            binding,
            registry_revision,
            "submission_control_service",
            {"machine_name": getattr(binding, "machine_name", None), "continuation": continuation},
            source_revisions=None,
        )

    def prepare_observation_service(self, binding: object, registry_revision: int) -> ProjectIORequest:
        """Persist one shared-only observation projection maintenance slice."""
        return self._prepare_request(
            binding,
            registry_revision,
            "observation_service",
            {"machine_name": getattr(binding, "machine_name", None)},
            source_revisions=None,
        )

    def prepare_progress_projection(
        self,
        binding: object,
        registry_revision: int,
        *,
        context: Mapping[str, Any],
        projection: Mapping[str, Any] | None,
    ) -> ProjectIORequest:
        """Observe or publish one frozen producer context without a local worker write."""
        return self._prepare_request(
            binding,
            registry_revision,
            "progress_projection",
            {"machine_name": getattr(binding, "machine_name", None), "context": context, "projection": projection},
            source_revisions={},
        )

    def prepare_recovery_admission(self, binding: object, registry_revision: int) -> ProjectIORequest:
        """Prepare shared recovery ownership and root admission, not local capture."""
        return self._prepare_request(
            binding,
            registry_revision,
            "recovery_admission",
            {"machine_name": getattr(binding, "machine_name", None)},
            source_revisions={},
        )

    def resolve_stale_recovery_admission(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "recovery_admission":
            raise ValueError("stale recovery admission resolution requires recovery_admission")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_recovery_admission_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="recovery_admission")

    def prepare_recovery_capture_transition(
        self, binding: object, registry_revision: int, *, completion_digest: str, phase: str
    ) -> ProjectIORequest:
        return self._prepare_request(
            binding,
            registry_revision,
            "recovery_capture_transition",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "completion_digest": completion_digest,
                "phase": phase,
            },
            source_revisions={},
        )

    def resolve_stale_recovery_capture_transition(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "recovery_capture_transition":
            raise ValueError("stale capture transition resolution requires recovery_capture_transition")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_recovery_capture_transition_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(
            request_id, request, operation_kind="recovery_capture_transition"
        )

    def prepare_recovery_group_authority(
        self, binding: object, registry_revision: int, *, completion_digest: str
    ) -> ProjectIORequest:
        return self._prepare_request(
            binding,
            registry_revision,
            "recovery_group_authority",
            {"machine_name": getattr(binding, "machine_name", None), "completion_digest": completion_digest},
            source_revisions={},
        )

    def resolve_stale_recovery_group_authority(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "recovery_group_authority":
            raise ValueError("stale Group authority resolution requires recovery_group_authority")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_recovery_group_authority_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="recovery_group_authority")

    def prepare_recovery_source_release(
        self, binding: object, registry_revision: int, *, completion_digest: str
    ) -> ProjectIORequest:
        return self._prepare_request(
            binding,
            registry_revision,
            "recovery_source_release",
            {"machine_name": getattr(binding, "machine_name", None), "completion_digest": completion_digest},
            source_revisions={},
        )

    def resolve_stale_recovery_source_release(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "recovery_source_release":
            raise ValueError("stale source release resolution requires recovery_source_release")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_recovery_source_release_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="recovery_source_release")

    def prepare_recovery_source_hold(
        self, binding: object, registry_revision: int, *, capture_id: str
    ) -> ProjectIORequest:
        """Establish/replay one retained source hold without target worker writes."""
        return self._prepare_request(
            binding,
            registry_revision,
            "recovery_source_hold",
            {"machine_name": getattr(binding, "machine_name", None), "capture_id": capture_id},
            source_revisions={},
        )

    def resolve_stale_recovery_source_hold(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "recovery_source_hold":
            raise ValueError("stale source retention resolution requires recovery_source_hold")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_recovery_source_hold_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="recovery_source_hold")

    def prepare_legacy_capture_scan(
        self,
        binding: object,
        registry_revision: int,
        *,
        capture_id: str,
        backfill_id: str,
        backfill_revision: int,
        lane: str,
        cursor: Mapping[str, Any],
    ) -> ProjectIORequest:
        return self._prepare_request(
            binding,
            registry_revision,
            "legacy_capture_scan",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "capture_id": capture_id,
                "backfill_id": backfill_id,
                "backfill_revision": backfill_revision,
                "lane": lane,
                "cursor": dict(cursor),
            },
            source_revisions={},
        )

    def resolve_stale_legacy_capture_scan(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "legacy_capture_scan":
            raise ValueError("stale source discovery resolution requires legacy_capture_scan")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_legacy_capture_scan_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="legacy_capture_scan")

    def prepare_legacy_capture_read(
        self,
        binding: object,
        registry_revision: int,
        *,
        capture_id: str,
        backfill_id: str,
        backfill_revision: int,
        lane: str,
        relative: str,
    ) -> ProjectIORequest:
        """Read one exact retained source record without local worker mutations."""
        return self._prepare_request(
            binding,
            registry_revision,
            "legacy_capture_read",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "capture_id": capture_id,
                "backfill_id": backfill_id,
                "backfill_revision": backfill_revision,
                "lane": lane,
                "relative": relative,
            },
            source_revisions={},
        )

    def resolve_stale_legacy_capture_read(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "legacy_capture_read":
            raise ValueError("stale source read resolution requires legacy_capture_read")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_legacy_capture_read_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="legacy_capture_read")

    def reset_ambiguous_progress_projection_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="progress_projection")

    def resolve_stale_progress_projection(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "progress_projection":
            raise ValueError("stale progress resolution requires progress_projection")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_observation_service_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="observation_service")

    def resolve_stale_observation_service(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "observation_service":
            raise ValueError("stale observation repair resolution requires observation_service.")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_submission_control_service_for_retry(self, request_id: str, request: ProjectIORequest) -> bool:
        return self._reset_ambiguous_request_for_retry(request_id, request, operation_kind="submission_control_service")

    def resolve_stale_submission_control_service(self, request_id: str, request: ProjectIORequest) -> bool:
        if request.operation_kind != "submission_control_service":
            raise ValueError("stale Submission repair resolution requires submission_control_service.")
        return self._resolve_stale_request(request_id, request)

    def reset_ambiguous_upgrade_service_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Resume the durable upgrade journal only after exact worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="upgrade_service",
        )

    def resolve_stale_upgrade_service(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Discard stale scheduling evidence; the shared journal owns migration recovery."""
        if current_request.operation_kind != "upgrade_service":
            raise ValueError("stale resolution requires upgrade_service.")
        return self._resolve_stale_request(request_id, current_request)

    def prepare_activation_observe(
        self,
        binding: object,
        registry_revision: int,
        *,
        replay_epoch: str | None = None,
        replay_sequence: int = 0,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one bounded read-only activation checkpoint observation."""
        return self._prepare_request(
            binding,
            registry_revision,
            "activation_observe",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "replay_epoch": replay_epoch,
                "replay_sequence": replay_sequence,
            },
            source_revisions=source_revisions,
        )

    def prepare_activation_consumer_register(
        self,
        binding: object,
        registry_revision: int,
        *,
        process_fence: str,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one fenced activation-consumer registration request."""
        return self._prepare_request(
            binding,
            registry_revision,
            "activation_consumer_register",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "process_fence": process_fence,
            },
            source_revisions=source_revisions,
        )

    def prepare_activation_consumer_ack(
        self,
        binding: object,
        registry_revision: int,
        *,
        process_fence: str,
        epoch: str,
        sequence: int,
        reconstructed_floor: int | None = None,
        require_current: bool = False,
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one bounded activation acknowledgement request."""
        return self._prepare_request(
            binding,
            registry_revision,
            "activation_consumer_ack",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "process_fence": process_fence,
                "epoch": epoch,
                "sequence": sequence,
                "reconstructed_floor": reconstructed_floor,
                "require_current": require_current,
            },
            source_revisions=source_revisions,
        )

    def prepare_activation_consumer_retire(
        self,
        binding: object,
        registry_revision: int,
    ) -> ProjectIORequest:
        """Persist one exact removed-generation consumer retirement request."""
        return self._prepare_request(
            binding,
            registry_revision,
            "activation_consumer_retire",
            {"machine_name": getattr(binding, "machine_name", None)},
            source_revisions={},
        )

    def prepare_scheduling_readiness_publish(
        self,
        binding: object,
        registry_revision: int,
        parameters: Mapping[str, Any],
    ) -> ProjectIORequest:
        """Persist one generation-fenced Project readiness check and publication."""
        return self._prepare_request(
            binding, registry_revision, "scheduling_readiness_publish", parameters, source_revisions={}
        )

    def prepare_authority_service(
        self,
        binding: object,
        registry_revision: int,
        *,
        task_id: str,
        attempt_id: str,
        attempt_number: int,
        fencing_token: int,
        reservation_id: str | None,
        process_identity: Mapping[str, object],
        source_revisions: Mapping[str, object] | None = None,
    ) -> ProjectIORequest:
        """Persist one bounded point-in-time observation that grants no authority."""
        return self._prepare_request(
            binding,
            registry_revision,
            "authority_service",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "service_action": "observe_current_attempt",
                "task_id": task_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": fencing_token,
                "reservation_id": reservation_id,
                "process_identity": dict(process_identity),
            },
            source_revisions=source_revisions,
        )

    def prepare_authority_renewal(
        self,
        binding: object,
        registry_revision: int,
        *,
        task_id: str,
        attempt_id: str,
        attempt_number: int,
        fencing_token: int,
        reservation_id: str | None,
        process_identity: Mapping[str, object],
        source_revisions: Mapping[str, object],
    ) -> ProjectIORequest:
        """Persist a lease check tied to exact Task and Attempt revisions."""
        return self._prepare_request(
            binding,
            registry_revision,
            "authority_renewal",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "task_id": task_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": fencing_token,
                "reservation_id": reservation_id,
                "process_identity": dict(process_identity),
            },
            source_revisions=source_revisions,
        )

    def prepare_authority_orphan_recovery(
        self,
        binding: object,
        registry_revision: int,
        *,
        task_id: str,
        attempt_id: str,
        attempt_number: int,
        fencing_token: int,
        reservation_id: str | None,
        process_identity: Mapping[str, object],
        binding_signature: Sequence[str],
        source_revisions: Mapping[str, object] | None = None,
        replay_only: bool = False,
    ) -> ProjectIORequest:
        """Prepare one shared-only live orphan recovery CAS."""
        return self._prepare_request(
            binding,
            registry_revision,
            "authority_orphan_recovery",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "task_id": task_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": fencing_token,
                "reservation_id": reservation_id,
                "process_identity": dict(process_identity),
                "binding_signature": list(binding_signature),
                "replay_only": replay_only,
            },
            source_revisions=source_revisions or {"task": None, "attempt_digest": None},
        )

    def prepare_authority_termination_commit(
        self,
        binding: object,
        registry_revision: int,
        *,
        task_id: str,
        attempt_id: str,
        attempt_number: int,
        fencing_token: int,
        reservation_id: str | None,
        decision_id: str,
        decision_token: int,
        authority_outcome: str,
        reason: str,
        process_identity: Mapping[str, object],
        source_revisions: Mapping[str, object],
    ) -> ProjectIORequest:
        """Persist one exact replayable shared termination commitment."""
        parameters = {
            "machine_name": getattr(binding, "machine_name", None),
            "task_id": task_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": fencing_token,
            "reservation_id": reservation_id,
            "decision_id": decision_id,
            "decision_token": decision_token,
            "authority_outcome": authority_outcome,
            "reason": reason,
            "process_identity": dict(process_identity),
        }
        return self._prepare_request(
            binding,
            registry_revision,
            "authority_termination_commit",
            parameters,
            source_revisions=source_revisions,
        )

    def prepare_authority_terminal_observe(
        self,
        binding: object,
        registry_revision: int,
        *,
        task_id: str,
        attempt_id: str,
        attempt_number: int,
        fencing_token: int,
        reservation_id: str | None,
        process_identity: Mapping[str, object],
        mode: str,
    ) -> ProjectIORequest:
        """Persist one read-only observation of exact terminal authority state."""
        return self._prepare_request(
            binding,
            registry_revision,
            "authority_terminal_observe",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "task_id": task_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": fencing_token,
                "reservation_id": reservation_id,
                "process_identity": dict(process_identity),
                "mode": mode,
            },
            source_revisions={},
        )

    def prepare_authority_terminal_publish(
        self,
        binding: object,
        registry_revision: int,
        *,
        task_id: str,
        attempt_id: str,
        attempt_number: int,
        fencing_token: int,
        reservation_id: str | None,
        process_identity: Mapping[str, object],
        mode: str,
        phase: str,
        reason: str,
        exit_code: int | None,
        termination_result: str | None,
        source_revisions: Mapping[str, object],
        transition_digest: str,
    ) -> ProjectIORequest:
        """Persist one exact replayable terminal publication request."""
        digest = authority_terminal_transition_digest(
            mode=mode,
            task_id=task_id,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=fencing_token,
            machine_name=getattr(binding, "machine_name", None),
            reservation_id=reservation_id,
            process_identity=process_identity,
            phase=phase,
            reason=reason,
            exit_code=exit_code,
            termination_result=termination_result,
        )
        if transition_digest != digest:
            raise ValueError("transition_digest differs from the canonical terminal transition.")
        return self._prepare_request(
            binding,
            registry_revision,
            "authority_terminal_publish",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "task_id": task_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": fencing_token,
                "reservation_id": reservation_id,
                "process_identity": dict(process_identity),
                "mode": mode,
                "phase": phase,
                "reason": reason,
                "exit_code": exit_code,
                "termination_result": termination_result,
                "transition_digest": transition_digest,
            },
            source_revisions=source_revisions,
        )

    def prepare_authority_running_publish(
        self,
        binding: object,
        registry_revision: int,
        *,
        task_id: str,
        attempt_id: str,
        attempt_number: int,
        fencing_token: int,
        reservation_id: str,
        process_identity: Mapping[str, object],
        process_created_at: str,
    ) -> ProjectIORequest:
        """Persist one bounded request to publish the registered process as running."""
        return self._prepare_request(
            binding,
            registry_revision,
            "authority_running_publish",
            {
                "machine_name": getattr(binding, "machine_name", None),
                "task_id": task_id,
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": fencing_token,
                "reservation_id": reservation_id,
                "process_identity": dict(process_identity),
                "process_created_at": process_created_at,
            },
            source_revisions={},
        )

    def reset_ambiguous_authority_running_publish_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay the exact idempotent running publication after worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="authority_running_publish",
        )

    def resolve_stale_authority_running_publish(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay an ambiguous current-epoch publication before archiving it."""
        if (
            not isinstance(current_request, ProjectIORequest)
            or current_request.operation_kind != "authority_running_publish"
            or current_request.request_id != request_id
        ):
            raise ValueError("stale resolution requires authority_running_publish.")
        with exclusive(self.paths["project_io_lock"]):
            try:
                stored = self._load_request(request_id)
            except FileNotFoundError:
                return self._find_resolution(request_id, current_request) is not None
            if stored != current_request:
                return False
            try:
                result = self._load_result(request_id)
            except FileNotFoundError:
                result = None
            if result is not None and result.request != stored:
                raise ProjectIOProtocolError("result record does not repeat its exact request identity.")
        if result is None:
            self.start(request_id)
            return False
        if result.status == "outcome_unknown":
            if self.reset_ambiguous_authority_running_publish_for_retry(request_id, current_request):
                self.start(request_id)
            return False
        if result.status == "retryable_error":
            # A pre-write failure can be retried only under its original registry
            # revision. Release the obsolete slot so the new binding can validate
            # and publish from the retained process registration.
            registry_revision, _ = self.runtime.load_registry_snapshot()
            if registry_revision <= stored.registry_revision:
                return False
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_authority_termination_commit_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay the exact termination marker after proving worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="authority_termination_commit",
        )

    def resolve_stale_authority_termination_commit(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        if current_request.operation_kind != "authority_termination_commit" or current_request.request_id != request_id:
            raise ValueError("stale resolution requires authority_termination_commit.")
        result = self.load_result(request_id)
        if result is None or result.status in {"outcome_unknown", "retryable_error"}:
            self.start(request_id, reconcile_authority_termination_commit=True)
            return False
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_authority_terminal_observe(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        if current_request.operation_kind != "authority_terminal_observe":
            raise ValueError("stale resolution requires authority_terminal_observe.")
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_authority_terminal_publish_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay the exact terminal transition after proving worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="authority_terminal_publish",
        )

    def resolve_stale_authority_terminal_publish(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        if current_request.operation_kind != "authority_terminal_publish" or current_request.request_id != request_id:
            raise ValueError("stale resolution requires authority_terminal_publish.")
        result = self.load_result(request_id)
        if result is None or result.status in {"outcome_unknown", "retryable_error"}:
            self.start(request_id, reconcile_authority_terminal_publish=True)
            return False
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_activation_observe(self, request_id: str, current_request: ProjectIORequest) -> bool:
        if current_request.operation_kind != "activation_observe":
            raise ValueError("stale resolution requires activation_observe.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_primary_emptiness_verify(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Discard stale batched primary-emptiness verification after exact worker absence."""
        if current_request.operation_kind != "scheduler_verify_primary_emptiness":
            raise ValueError("stale resolution requires scheduler_verify_primary_emptiness.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_primary_probe(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Discard non-authorizing probe progress only after exact worker absence."""
        if current_request.operation_kind != "scheduler_primary_probe":
            raise ValueError("stale resolution requires scheduler_primary_probe.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_scheduler_quiescence_probe(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Discard non-authorizing scan progress only after exact worker absence."""
        if current_request.operation_kind != "scheduler_quiescence_probe":
            raise ValueError("stale resolution requires scheduler_quiescence_probe.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_idle_job_probe(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Discard obsolete Idle Job demand progress only after exact worker absence."""
        if current_request.operation_kind != "idle_job_probe":
            raise ValueError("stale resolution requires idle_job_probe.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_idle_decision_guard(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive the exact guard session after its worker has exited."""
        if current_request.operation_kind != "idle_decision_guard":
            raise ValueError("stale resolution requires idle_decision_guard.")
        return self._resolve_stale_request(request_id, current_request, blocking=False)

    def _validate_project_event_source(self, project_id: str, bucket: str, filename: str, sha256: str) -> None:
        """Validate the exact source path and digest without following local links."""
        path = machine_project_paths(self.root, project_id)["events"] / bucket / filename
        relative = path.relative_to(self.root)
        current = self.root
        for part in relative.parts[:-1]:
            try:
                metadata = current.stat(follow_symlinks=False)
            except FileNotFoundError as exc:
                raise ProjectIOProtocolError("maintenance event source directory is missing.") from exc
            if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
                raise ProjectIOProtocolError("maintenance event source directory is not locally owned.")
            current = current / part
        try:
            parent_metadata = current.stat(follow_symlinks=False)
            metadata = path.stat(follow_symlinks=False)
        except FileNotFoundError as exc:
            raise ProjectIOProtocolError("maintenance event source is missing.") from exc
        if not stat.S_ISDIR(parent_metadata.st_mode) or parent_metadata.st_uid != os.geteuid():
            raise ProjectIOProtocolError("maintenance event source parent is not locally owned.")
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid() or metadata.st_nlink != 1:
            raise ProjectIOProtocolError("maintenance event source is not a locally owned regular file.")

        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            opened_metadata = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(opened_metadata.st_mode)
                or opened_metadata.st_uid != os.geteuid()
                or opened_metadata.st_nlink != 1
                or (opened_metadata.st_dev, opened_metadata.st_ino) != (metadata.st_dev, metadata.st_ino)
            ):
                raise ProjectIOProtocolError("maintenance event source changed during validation.")
            encoded = handle.read(PROJECT_IO_MAX_RECORD_BYTES + 1)
        if len(encoded) > PROJECT_IO_MAX_RECORD_BYTES:
            raise ProjectIOProtocolError("maintenance event source exceeds the local event size limit.")
        if hashlib.sha256(encoded).hexdigest() != sha256:
            raise ProjectIOProtocolError("maintenance event source digest changed before request preparation.")

    def retire_maintenance_event_source(self, request: ProjectIORequest) -> bool:
        """Delete only the exact digest-bound source of a consumed flush result."""
        if request.operation_kind != "maintenance_flush_event" or request.runtime_id != self.runtime_id:
            raise ValueError("maintenance event retirement requires a current flush request.")
        parameters = request.parameters
        events_root = machine_project_paths(self.root, request.project_id)["events"]
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            events_fd = os.open(events_root, directory_flags)
        except (FileNotFoundError, OSError):
            return False
        try:
            root_metadata = os.fstat(events_fd)
            if not stat.S_ISDIR(root_metadata.st_mode) or root_metadata.st_uid != os.geteuid():
                return False
            try:
                bucket_fd = os.open(parameters["bucket"], directory_flags, dir_fd=events_fd)
            except (FileNotFoundError, OSError):
                return False
            try:
                bucket_metadata = os.fstat(bucket_fd)
                if not stat.S_ISDIR(bucket_metadata.st_mode) or bucket_metadata.st_uid != os.geteuid():
                    return False
                filename = parameters["filename"]
                quarantine = f".{filename}.{uuid.uuid4().hex}.retire"
                try:
                    os.replace(filename, quarantine, src_dir_fd=bucket_fd, dst_dir_fd=bucket_fd)
                except (FileNotFoundError, OSError):
                    return False
                is_exact = False
                try:
                    metadata = os.stat(quarantine, dir_fd=bucket_fd, follow_symlinks=False)
                    if stat.S_ISREG(metadata.st_mode) and metadata.st_uid == os.geteuid() and metadata.st_nlink == 1:
                        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
                        descriptor = os.open(quarantine, flags, dir_fd=bucket_fd)
                        with os.fdopen(descriptor, "rb") as handle:
                            opened = os.fstat(handle.fileno())
                            encoded = handle.read(PROJECT_IO_MAX_RECORD_BYTES + 1)
                        is_exact = (
                            (opened.st_dev, opened.st_ino) == (metadata.st_dev, metadata.st_ino)
                            and len(encoded) <= PROJECT_IO_MAX_RECORD_BYTES
                            and hashlib.sha256(encoded).hexdigest() == parameters["sha256"]
                        )
                except (FileNotFoundError, OSError):
                    is_exact = False
                if is_exact:
                    os.unlink(quarantine, dir_fd=bucket_fd)
                    os.fsync(bucket_fd)
                    return True
                try:
                    os.link(
                        quarantine,
                        filename,
                        src_dir_fd=bucket_fd,
                        dst_dir_fd=bucket_fd,
                        follow_symlinks=False,
                    )
                except (FileExistsError, FileNotFoundError, OSError):
                    # A concurrent replacement remains canonical. Preserve the
                    # displaced source under its recovery name.
                    return False
                os.unlink(quarantine, dir_fd=bucket_fd)
                os.fsync(bucket_fd)
                return False
            finally:
                os.close(bucket_fd)
        finally:
            os.close(events_fd)

    def reset_ambiguous_maintenance_event_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Make an exact idempotent event publication replayable after exit."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="maintenance_flush_event",
        )

    def reset_ambiguous_maintenance_descriptor_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Make one exact descriptor-advance request replayable after worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="maintenance_descriptor_advance",
        )

    def resolve_stale_maintenance_event(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive an obsolete event request only after proving worker absence."""
        if current_request.operation_kind != "maintenance_flush_event":
            raise ValueError("stale event resolution requires maintenance_flush_event.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_maintenance_descriptor(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive obsolete descriptor maintenance only after proving worker absence."""
        if current_request.operation_kind != "maintenance_descriptor_advance":
            raise ValueError("stale descriptor resolution requires maintenance_descriptor_advance.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_scheduler_work(self, request: ProjectIORequest) -> bool:
        """Archive obsolete scheduling work only after proving worker absence."""
        if request.operation_kind not in SCHEDULER_WORK_OPERATIONS:
            raise ValueError("Expected a due-offer or ready-index request.")
        return self._resolve_stale_request(request.request_id, request)

    def reset_ambiguous_machine_snapshot_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay the same fixed-time advisory replace after proving worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="machine_snapshot_publish",
        )

    def resolve_stale_machine_snapshot(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive an obsolete snapshot request only after proving worker absence."""
        if current_request.operation_kind != "machine_snapshot_publish":
            raise ValueError("stale snapshot resolution requires machine_snapshot_publish.")
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_registration_renew_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay the same exact registration renewal after proving worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="registration_renew",
        )

    def resolve_stale_registration_renew(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive an obsolete registration renewal only after proving worker absence."""
        if current_request.operation_kind != "registration_renew":
            raise ValueError("stale resolution requires registration_renew.")
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_activation_consumer_register_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay the exact idempotent consumer registration after worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="activation_consumer_register",
        )

    def resolve_stale_activation_consumer_register(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        if current_request.operation_kind != "activation_consumer_register":
            raise ValueError("stale resolution requires activation_consumer_register.")
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_activation_consumer_ack_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay the exact idempotent acknowledgement after worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="activation_consumer_ack",
        )

    def resolve_stale_activation_consumer_ack(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        if current_request.operation_kind != "activation_consumer_ack":
            raise ValueError("stale resolution requires activation_consumer_ack.")
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_activation_consumer_retire_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="activation_consumer_retire",
        )

    def resolve_stale_activation_consumer_retire(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        if current_request.operation_kind != "activation_consumer_retire":
            raise ValueError("stale resolution requires activation_consumer_retire.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_authority_service(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive an obsolete read-only authority observation after worker absence."""
        if current_request.operation_kind != "authority_service":
            raise ValueError("stale resolution requires authority_service.")
        return self._resolve_stale_request(request_id, current_request)

    def resolve_stale_authority_renewal(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive an obsolete lease check after proving worker absence."""
        if current_request.operation_kind != "authority_renewal" or current_request.request_id != request_id:
            raise ValueError("stale resolution requires authority_renewal.")
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_authority_orphan_recovery_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay an exact orphan recovery after worker absence."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="authority_orphan_recovery",
        )

    def resolve_stale_authority_orphan_recovery(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay an ambiguous orphan CAS before archiving its result."""
        if current_request.operation_kind != "authority_orphan_recovery" or current_request.request_id != request_id:
            raise ValueError("stale resolution requires authority_orphan_recovery.")
        result = self.load_result(request_id)
        if result is None or result.status in {"outcome_unknown", "retryable_error"}:
            self.start(request_id, reconcile_authority_orphan_recovery=True)
            return False
        return self._resolve_stale_request(request_id, current_request)

    def prepare_closed_request(
        self,
        binding: object,
        registry_revision: int,
        request_spec: GroupServiceRequestSpec,
    ) -> ProjectIORequest:
        """Persist one validated request specification from a closed service boundary."""
        if not isinstance(request_spec, GroupServiceRequestSpec):
            raise ValueError("closed request preparation requires a GroupServiceRequestSpec.")
        return self._prepare_request(
            binding,
            registry_revision,
            request_spec.operation_kind,
            request_spec.parameters,
            source_revisions=None,
        )

    def _prepare_request(
        self,
        binding: object | None,
        registry_revision: int,
        operation_kind: str,
        parameters: Mapping[str, Any],
        *,
        source_revisions: Mapping[str, object] | None,
        request_id: str | None = None,
        provisional_offer_id: str | None = None,
    ) -> ProjectIORequest:
        if operation_kind == "idle_decision_guard":
            project_id = IDLE_DECISION_GUARD_PROJECT_ID
            shared_root = self.root
            registration_generation = self.runtime_id
        else:
            project_id = getattr(binding, "project_id", None)
            shared_root = getattr(binding, "shared_root", None)
            registration_generation = getattr(binding, "registration_generation", None)
        if registration_generation is None:
            raise ValueError(f"{operation_kind} requires a registration_generation.")
        if type(registry_revision) is not int or registry_revision < 0:
            raise ValueError("registry_revision must be a nonnegative integer.")
        canonical_root = str(shared_root)
        request_id = request_id or uuid.uuid4().hex
        with exclusive(self.paths["project_io_lock"]):
            epoch = self._load_epoch()
            if not epoch.active:
                raise ProjectIOProtocolError("executor epoch is fenced.")
            requests, processes, _results = self._reconcile_locked(epoch=epoch)
            if not self._free_request_slots(epoch, requests, processes):
                raise ProjectIOProtocolError("executor capacity is saturated.")
            identity = (self.runtime_id, project_id, registration_generation)
            if any(
                (request.runtime_id, request.project_id, request.registration_generation) == identity
                for request in requests.values()
            ):
                raise ProjectIOProtocolError("an unresolved request already exists for this exact binding.")
            request = ProjectIORequest(
                protocol_version=PROJECT_IO_PROTOCOL_VERSION,
                runtime_id=self.runtime_id,
                executor_epoch=epoch.executor_epoch,
                request_id=request_id,
                operation_kind=operation_kind,
                project_id=project_id,
                canonical_shared_root=canonical_root,
                registration_generation=registration_generation,
                registry_revision=registry_revision,
                source_revisions=source_revisions if source_revisions is not None else {},
                provisional_offer_id=provisional_offer_id,
                prepared_at=utc_now(),
                parameters=parameters,
            )
            if operation_kind == "scheduler_claim":
                offer = request.parameters["offer"]
                if (
                    offer["executor_epoch"] != epoch.executor_epoch
                    or offer["request_id"] != request.request_id
                    or offer["project_id"] != request.project_id
                    or offer["shared_root"] != request.canonical_shared_root
                    or offer["registration_generation"] != request.registration_generation
                    or offer["offer_id"] != request.provisional_offer_id
                ):
                    raise ProjectIOProtocolError("claim offer does not match its executor request identity.")
            path = self._record_path("requests", request_id)
            if self._validate_local_path(path, must_exist=False):
                raise ProjectIOProtocolError("random request ID collided with durable evidence.")
            self._write_record(path, request.to_dict(), "project_io_request")
            self._notify_tracker_prepared(request)
            return request

    def start(
        self,
        request_id: str,
        *,
        reconcile_fenced_claim: bool = False,
        reconcile_authority_orphan_recovery: bool = False,
        reconcile_authority_termination_commit: bool = False,
        reconcile_authority_terminal_publish: bool = False,
        idle_guard_socket: socket.socket | None = None,
    ) -> ProjectIOProcess | None:
        """Assign a prepared request to a worker after publishing exact process evidence."""
        with exclusive(self.paths["project_io_lock"]):
            epoch = self._load_epoch()
            if not epoch.active:
                self._notify_tracker_invalidated("executor_epoch_changed")
                raise ProjectIOProtocolError("executor epoch is fenced.")
            requests, processes, results = self._reconcile_locked(epoch=epoch)
            request = requests.get(request_id)
            if request is None:
                self._notify_tracker_invalidated("request_missing_on_start")
                raise ProjectIOProtocolError("prepared request does not exist.")
            if idle_guard_socket is not None and (
                request.operation_kind != "idle_decision_guard"
                or idle_guard_socket.family != socket.AF_UNIX
                or idle_guard_socket.type != socket.SOCK_SEQPACKET
                or idle_guard_socket.fileno() < 0
            ):
                raise ProjectIOProtocolError("a live Unix seqpacket socket requires idle_decision_guard.")
            is_fenced_claim_reconciliation = reconcile_fenced_claim and request.operation_kind == "scheduler_claim"
            is_authority_orphan_reconciliation = (
                reconcile_authority_orphan_recovery and request.operation_kind == "authority_orphan_recovery"
            )
            is_authority_termination_reconciliation = (
                reconcile_authority_termination_commit and request.operation_kind == "authority_termination_commit"
            )
            is_authority_terminal_reconciliation = (
                reconcile_authority_terminal_publish and request.operation_kind == "authority_terminal_publish"
            )
            if reconcile_authority_orphan_recovery and not is_authority_orphan_reconciliation:
                raise ProjectIOProtocolError(
                    "authority orphan recovery reconciliation requires authority_orphan_recovery."
                )
            if reconcile_authority_termination_commit and not is_authority_termination_reconciliation:
                raise ProjectIOProtocolError(
                    "authority termination reconciliation requires authority_termination_commit."
                )
            if reconcile_authority_terminal_publish and not is_authority_terminal_reconciliation:
                raise ProjectIOProtocolError("authority terminal reconciliation requires authority_terminal_publish.")
            if (
                request.executor_epoch != epoch.executor_epoch
                and not is_fenced_claim_reconciliation
                and not is_authority_orphan_reconciliation
                and not is_authority_termination_reconciliation
                and not is_authority_terminal_reconciliation
            ):
                self._notify_tracker_invalidated("executor_epoch_changed")
                raise ProjectIOProtocolError("prepared request belongs to a fenced executor epoch.")
            if request_id in processes:
                self._notify_tracker_started(request, active_request_ids=requests.keys())
                return processes.get(request_id)
            if request_id in results and not (
                (
                    is_authority_orphan_reconciliation
                    or is_authority_termination_reconciliation
                    or is_authority_terminal_reconciliation
                )
                and results[request_id].status in {"outcome_unknown", "retryable_error"}
            ):
                self._notify_tracker_invalidated("start_saw_terminal_result")
                return None
            previous_child = self._children.get(request_id)
            if previous_child is not None:
                if previous_child.poll() is None:
                    return None
                self._children.pop(request_id, None)
            worker = self._pool.idle()
            if worker is None:
                worker = self._pool.spawn(self.root, epoch.executor_epoch, self.start_diagnostics)
                if worker is None:
                    self._notify_tracker_invalidated("worker_spawn_blocked")
                    return None
            worker.request_id = request_id
            worker.previous_result = results.get(request_id)
            self._children[request_id] = worker.child
            try:
                ticks = self._worker_start_ticks(worker.child)
                if ticks is None:
                    worker.channel.close()
                    self._notify_tracker_invalidated("worker_start_failed")
                    return None
                process = ProjectIOProcess(request, worker.child.pid, ticks, utc_now(), "running")
                worker.process = process
                path = self._record_path("processes", request_id)
                if self._validate_local_path(path, must_exist=False):
                    raise ProjectIOProtocolError("process evidence already exists for this request.")
                self._write_record(path, process.to_dict(), "project_io_process")
                flags = [
                    name
                    for name, enabled in (
                        ("reconcile_fenced_claim", is_fenced_claim_reconciliation),
                        ("reconcile_authority_orphan_recovery", is_authority_orphan_reconciliation),
                        ("reconcile_authority_termination_commit", is_authority_termination_reconciliation),
                        ("reconcile_authority_terminal_publish", is_authority_terminal_reconciliation),
                    )
                    if enabled
                ]
                worker.dispatch(request_id, flags, idle_guard_socket)
            except BaseException:
                worker.channel.close()
                self._notify_tracker_invalidated("worker_dispatch_failed")
                raise
            self._notify_tracker_started(request, active_request_ids=requests.keys())
            return process

    def _worker_start_ticks(self, child: subprocess.Popen[bytes]) -> int | None:
        deadline = time.monotonic() + _START_IDENTITY_SECONDS
        ticks = _process_start_time_ticks(child.pid)
        if ticks is None:
            with self.start_diagnostics.measure("project_io.start.tick_retry"):
                while ticks is None and time.monotonic() < deadline:
                    if child.poll() is not None:
                        return None
                    self.start_diagnostics.increment("project_io.start.tick_retries")
                    time.sleep(0.01)
                    ticks = _process_start_time_ticks(child.pid)
        return ticks

    def poll(self) -> dict[str, Any]:
        """Reconcile current process identities without waiting for any worker."""
        try:
            with exclusive(self.paths["project_io_lock"], blocking=False) as acquired:
                if not acquired:
                    return self._unknown_status()
                records = self._reconcile_locked()
                try:
                    return self._status_from_records(self._load_epoch(), *records)
                except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
                    return self._unknown_status()
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
            self._reconciliation_unknown = True
            return self._unknown_status()

    def note_idle_guard_response(self, request_id: str) -> None:
        """Refresh this controller's health baseline after an exact verified guard response."""
        if not _RECORD_ID.fullmatch(request_id):
            raise ValueError("request_id must be a lowercase 32-character hexadecimal ID.")
        self._idle_guard_response = (request_id, time.time())

    def publish_idle_guard_response(self, request: ProjectIORequest) -> None:
        """Publish verified session progress during dispatch for independent status readers."""
        response = self._idle_guard_response
        if response is None or response[0] != request.request_id:
            return
        previous = self._published_guard_response
        if previous and previous[0] == response[0] and response[1] - previous[1] < 1:
            return
        self._write_record(
            self.paths["project_io_root"] / "idle-guard-response.json",
            {"request_id": request.request_id, "executor_epoch": request.executor_epoch, "observed_at": response[1]},
            "idle_guard_response",
        )
        self._published_guard_response = response

    def read_idle_evidence_locked(self) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        """Read without changing transport. The observer owns the cancellable lock lease."""
        epoch = self._load_epoch()
        if not epoch.active or self._reconciliation_unknown:
            return self._unknown_status(), ()
        requests, processes, results = self._scan_records()
        if any(request.executor_epoch != epoch.executor_epoch for request in requests.values()):
            return self._unknown_status(), ()
        status = self._status_from_records(epoch, requests, processes, results, require_reconciled=True)
        return status, tuple(sorted(requests.values(), key=lambda request: request.request_id))

    def admission_snapshot(self, *, replay_archives: bool) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        """Reconcile and read exact admission evidence under one nonblocking lock."""
        try:
            with exclusive(self.paths["project_io_lock"], blocking=False) as acquired:
                if not acquired:
                    return self._unknown_status(), ()
                epoch = self._load_epoch()
                if not epoch.active:
                    return self._unknown_status(), ()

                requests, processes, results = self._reconcile_locked(replay_archives=replay_archives, epoch=epoch)
                # All record publishers share this lock. Process lifetime is
                # independent, so status still checks each live process identity.
                status = self._status_from_records(epoch, requests, processes, results, require_reconciled=True)
                current_epoch = self._load_epoch()
                if not current_epoch.active or current_epoch.executor_epoch != epoch.executor_epoch:
                    return self._unknown_status(), ()
                return status, tuple(sorted(requests.values(), key=lambda request: request.request_id))
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            self._reconciliation_unknown = True
            return self._unknown_status(), ()

    def unresolved_requests(self) -> tuple[ProjectIORequest, ...]:
        """Return exact unresolved requests without resolving or consuming them."""
        with exclusive(self.paths["project_io_lock"]):
            epoch = self._load_epoch()
            if not epoch.active:
                raise ProjectIOProtocolError("executor epoch is fenced.")
            requests, _, _ = self._reconcile_locked(replay_archives=False, epoch=epoch)
            current_epoch = self._load_epoch()
            if not current_epoch.active or current_epoch.executor_epoch != epoch.executor_epoch:
                raise ProjectIOProtocolError("executor epoch changed while reading unresolved requests.")
            return tuple(sorted(requests.values(), key=lambda request: request.request_id))

    def _retire_prior_incarnation_v146_records_locked(self, epoch: ProjectIOEpoch) -> bool:
        """QQTOOLS-COMPAT-0037: Retire dead prior-epoch v1.4.6 envelopes on restart."""
        from ...runtime.worker_lock_wait import clear_worker_wait

        request_ids, requests_overflow = self._directory_ids(
            "requests", limit=PROJECT_IO_CAPACITY + 1, discard_temporaries=True
        )
        process_ids, processes_overflow = self._directory_ids(
            "processes", limit=PROJECT_IO_CAPACITY + 1, discard_temporaries=True
        )
        result_ids, results_overflow = self._directory_ids(
            "results", limit=PROJECT_IO_CAPACITY + 1, discard_temporaries=True
        )
        all_ids = set(request_ids) | set(process_ids) | set(result_ids)
        if requests_overflow or processes_overflow or results_overflow or len(all_ids) > PROJECT_IO_CAPACITY:
            return False
        req_set = set(request_ids)
        proc_set = set(process_ids)
        res_set = set(result_ids)
        retired_any = False
        for request_id in sorted(all_ids):
            try:
                if request_id in req_set:
                    self._load_request(request_id)
                if request_id in proc_set:
                    self._load_process(request_id)
                if request_id in res_set:
                    self._load_result(request_id)
                continue
            except ProjectIOProtocolError:
                return False
            except ValueError:
                pass
            envelopes: dict[str, dict[str, Any]] = {}
            for lane, record_type, present in (
                ("requests", "project_io_request", request_id in req_set),
                ("processes", "project_io_process", request_id in proc_set),
                ("results", "project_io_result", request_id in res_set),
            ):
                if not present:
                    continue
                path = self._record_path(lane, request_id)
                self._validate_local_path(path, must_exist=True)
                try:
                    raw = json.loads(
                        read_json_bytes_limited(
                            path, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type=record_type
                        ).decode("utf-8")
                    )
                except (OSError, UnicodeDecodeError, ValueError):
                    return False
                if not isinstance(raw, dict) or set(raw) != {record_type} or not isinstance(raw[record_type], dict):
                    return False
                env = raw[record_type]
                req_part = env.get("request") if lane == "results" else env
                if (
                    not isinstance(req_part, dict)
                    or req_part.get("protocol_version") != PROJECT_IO_PROTOCOL_VERSION
                    or req_part.get("runtime_id") != self.runtime_id
                    or req_part.get("request_id") != request_id
                    or not isinstance(req_part.get("executor_epoch"), str)
                    or not req_part.get("executor_epoch")
                    or req_part.get("executor_epoch") == epoch.executor_epoch
                    or req_part.get("operation_kind") not in _LEGACY_V146_OPERATIONS
                ):
                    return False
                envelopes[lane] = env
            if "processes" in envelopes:
                proc_env = envelopes["processes"]
                pid = proc_env.get("pid")
                ticks = proc_env.get("start_time_ticks")
                if type(pid) is not int or pid <= 0 or type(ticks) is not int or ticks <= 0:
                    return False
                if inspect_process_identity(pid, ticks) != _PROCESS_ABSENT:
                    return False
                clear_worker_wait(self.paths, request_id, pid)
            req_env = envelopes.get("requests")
            if isinstance(req_env, dict) and req_env.get("operation_kind") == "scheduler_claim":
                params = req_env.get("parameters")
                offer = params.get("offer") if isinstance(params, dict) else None
                if isinstance(offer, dict):
                    try:
                        offer_identity = ReservationIdentity.from_record(
                            {
                                "reservation_id": offer.get("reservation_id"),
                                "acquisition_id": offer.get("acquisition_id"),
                                "project_id": offer.get("project_id"),
                                "shared_root": offer.get("shared_root"),
                                "task_id": offer.get("task_id"),
                                "attempt_id": offer.get("attempt_id"),
                                "fencing_token": offer.get("fencing_token"),
                                "gpu_ids": offer.get("gpu_ids") if offer.get("lane") == "gpu" else None,
                                "cpu_slots": offer.get("cpu_slots") if offer.get("lane") == "cpu" else None,
                                "executor_owner": {
                                    "executor_epoch": req_env.get("executor_epoch"),
                                    "request_id": request_id,
                                    "registration_generation": req_env.get("registration_generation"),
                                },
                            }
                        )
                        if classify_executor_offer(self.runtime.root, offer_identity) == "matching_provisional":
                            release_executor_offer(self.runtime.root, offer_identity, "prior_incarnation_v146_stale")
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                        pass
            for lane in ("processes", "results", "requests"):
                _durable_unlink(self._record_path(lane, request_id))
            self._children.pop(request_id, None)
            retired_any = True
        return retired_any

    def _reconcile_locked(
        self, *, replay_archives: bool = True, epoch: ProjectIOEpoch | None = None
    ) -> tuple[dict[str, ProjectIORequest], dict[str, ProjectIOProcess], dict[str, ProjectIOResult]]:
        # Reap children owned by this controller before consulting /proc. An
        # exited but unreaped child still has the same PID/start identity and
        # would otherwise be misclassified as a live worker indefinitely.
        self._reap_pool()
        try:
            epoch = epoch or self._load_epoch()
            try:
                requests, processes, results = self._scan_records(discard_temporaries=True)
            except ValueError:
                if not replay_archives or not self._retire_prior_incarnation_v146_records_locked(epoch):
                    raise
                requests, processes, results = self._scan_records(discard_temporaries=True)
        except BaseException:
            self._close_pool()
            raise
        for worker in self._pool.workers:
            if not epoch.active or worker.epoch != epoch.executor_epoch:
                worker.channel.close()
            elif worker.request_id is not None and not self._owns_pool_process(
                worker, processes.get(worker.request_id)
            ):
                self._abandon_pool_worker(worker)
        for request_id, process in tuple(processes.items()):
            state = inspect_process_identity(process.pid, process.start_time_ticks)
            result = results.get(request_id)
            worker = self._pool.find(request_id)
            if worker is not None and not worker.closed:
                if state == _PROCESS_LIVE:
                    if self._settle_pool_worker(worker, process, result, epoch):
                        del processes[request_id]
                        continue
                else:
                    worker.channel.close()
            if state == _PROCESS_UNVERIFIED:
                if process.state not in {"exit_unverified", "stop_targeted"}:
                    processes[request_id] = replace(process, state="exit_unverified")
                    self._write_record(
                        self._record_path("processes", request_id),
                        processes[request_id].to_dict(),
                        "project_io_process",
                    )
                continue
            if state == _PROCESS_LIVE:
                if process.state == "exit_unverified":
                    processes[request_id] = replace(process, state="running")
                    self._write_record(
                        self._record_path("processes", request_id),
                        processes[request_id].to_dict(),
                        "project_io_process",
                    )
                continue
            if result is None:
                request = requests[request_id]
                if request.operation_kind in _OUTCOME_UNKNOWN_ON_WORKER_EXIT:
                    result = ProjectIOResult(
                        request=request,
                        status="outcome_unknown",
                        reason_code="project_io_outcome_unknown",
                        completed_at=utc_now(),
                        evidence={},
                    )
                elif request.operation_kind in _RETRYABLE_ON_WORKER_EXIT:
                    result = ProjectIOResult(
                        request=request,
                        status="retryable_error",
                        reason_code="project_io_worker_exited_without_result",
                        completed_at=utc_now(),
                        evidence={},
                    )
                else:  # pragma: no cover - guarded by the exhaustive partition above.
                    raise ProjectIOProtocolError("worker-exit recovery policy is missing.")
                self._write_record(self._record_path("results", request_id), result.to_dict(), "project_io_result")
                results[request_id] = result
            self._retire_worker_process(request_id, process.pid)
            del processes[request_id]
            self._children.pop(request_id, None)
        if replay_archives:
            for request_id, request in tuple(requests.items()):
                if request_id in processes:
                    continue
                try:
                    archived = self._find_resolution(request_id, request)
                except ValueError:
                    # QQTOOLS-COMPAT-0037: Tolerate prior-epoch v1.4.6 resolved archive mismatch.
                    if (
                        request.executor_epoch != epoch.executor_epoch
                        and request.operation_kind in _LEGACY_V146_OPERATIONS
                    ):
                        archived = ("stale", None)
                    else:
                        raise
                if archived is None:
                    if request.executor_epoch == epoch.executor_epoch:
                        continue
                    result = results.get(request_id)
                    if request.operation_kind in {
                        "authority_termination_commit",
                        "authority_orphan_recovery",
                        "authority_terminal_publish",
                    } and (result is None or result.status in {"outcome_unknown", "retryable_error"}):
                        # Retry reset removes the ambiguous result before the next
                        # worker starts. A crash in that gap must retain the exact
                        # intent too. Replay-only workers verify committed markers;
                        # an intent that never committed cannot begin a stale write.
                        continue
                    if request.operation_kind == "scheduler_claim" and classify_executor_offer(
                        self.runtime.root, _claim_offer_identity(request)
                    ) not in {"matching_active", "matching_released"}:
                        # A new epoch does not erase ambiguous capacity. Keep
                        # the old exact request until claim reconciliation has
                        # converged its executor-owned offer.
                        continue
                    self._commit_resolution(request_id, "stale", request, results.get(request_id))
                else:
                    resolution, _result = archived
                    if resolution == "consumed" and request.executor_epoch == epoch.executor_epoch and epoch.active:
                        # The exact consumer may not have observed the return
                        # from the archive commit yet. Preserve its replayable
                        # result for this epoch; a later epoch may reclaim it.
                        continue
                for lane in ("processes", "results", "requests"):
                    _durable_unlink(self._record_path(lane, request_id))
                self._children.pop(request_id, None)
                del requests[request_id]
                results.pop(request_id, None)
        self._reconciliation_unknown = False
        return requests, processes, results

    def _reap_pool(self) -> None:
        self._pool.reap()
        for request_id, child in tuple(self._children.items()):
            if child.poll() is not None:
                self._children.pop(request_id, None)

    def _close_pool(self) -> None:
        for worker in self._pool.workers:
            worker.channel.close()

    def _owns_pool_process(self, worker: ProjectIOWorker, process: ProjectIOProcess | None) -> bool:
        assigned = worker.process
        return (
            process is not None
            and assigned is not None
            and self._children.get(process.request.request_id) is worker.child
            and process.request == assigned.request
            and process.pid == assigned.pid
            and process.start_time_ticks == assigned.start_time_ticks
        )

    def _abandon_pool_worker(self, worker: ProjectIOWorker) -> None:
        if worker.closed:
            return
        worker.channel.close()
        if worker.process is not None:
            self._signal_exact_process(worker.process, signal.SIGKILL)
        self._notify_tracker_invalidated("worker_abandoned")

    def _settle_pool_worker(
        self,
        worker: ProjectIOWorker,
        process: ProjectIOProcess,
        result: ProjectIOResult | None,
        epoch: ProjectIOEpoch,
    ) -> bool:
        """Retire acknowledged process evidence before the child can accept new work."""
        request_id = process.request.request_id
        ack = worker.acknowledged(request_id)
        fresh_result = result if result != worker.previous_result else None
        if ack is False or (fresh_result is not None and fresh_result.status != "completed"):
            self._abandon_pool_worker(worker)
            return False
        if ack is None:
            if fresh_result is not None:
                now = time.monotonic()
                if worker.ack_deadline is None:
                    worker.ack_deadline = now + _WORKER_ACK_SECONDS
                elif now >= worker.ack_deadline:
                    self._abandon_pool_worker(worker)
            return False
        if (
            not self._can_accept_pool_ack(worker, process, result, epoch)
            or worker.acknowledged(request_id, peek=True) is not None
        ):
            self._abandon_pool_worker(worker)
            return False
        try:
            self._retire_worker_process(request_id, process.pid)
        except BaseException:
            self._abandon_pool_worker(worker)
            raise
        self._pool.release(worker)
        self._children.pop(request_id, None)
        return True

    @staticmethod
    def _can_accept_pool_ack(
        worker: ProjectIOWorker, process: ProjectIOProcess, result: ProjectIOResult | None, epoch: ProjectIOEpoch
    ) -> bool:
        return (
            result is not None
            and result != worker.previous_result
            and result.status == "completed"
            and result.request == process.request
            and process.state == "running"
            and epoch.active
            and process.request.executor_epoch == worker.epoch == epoch.executor_epoch
        )

    def _retire_process_if_settled(self, process: ProjectIOProcess) -> bool:
        """Check only this request, as required by the idle guard retirement path."""
        request_id = process.request.request_id
        worker = self._pool.find(request_id)
        child = self._children.get(request_id)
        if child is not None:
            child.poll()
        state = inspect_process_identity(process.pid, process.start_time_ticks)
        if state == _PROCESS_ABSENT:
            self._retire_worker_process(request_id, process.pid)
            self._children.pop(request_id, None)
            if worker is not None:
                worker.channel.close()
            return True
        if state != _PROCESS_LIVE or worker is None or worker.closed or not self._owns_pool_process(worker, process):
            return False
        try:
            epoch = self._load_epoch()
            result = self.load_result(request_id)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            self._abandon_pool_worker(worker)
            raise
        if not epoch.active or worker.epoch != epoch.executor_epoch:
            worker.channel.close()
            return False
        return self._settle_pool_worker(worker, process, result, epoch)

    def load_result(self, request_id: str) -> ProjectIOResult | None:
        try:
            result = self._load_result(request_id)
        except FileNotFoundError:
            return None
        request = self._load_request(request_id)
        if result.request != request:
            raise ProjectIOProtocolError("result record does not repeat its exact request identity.")
        return result

    def release_unprepared_offer(self, identity: ReservationIdentity) -> bool:
        """Release an exact local offer only when no transport was ever prepared.

        Request publication and process start both use this lock. Missing all
        three live records proves that this offer cannot have a worker; existing
        or malformed evidence is never treated as absence.
        """
        if not isinstance(identity, ReservationIdentity) or identity.executor_request_id is None:
            raise ValueError("unprepared offer release requires an executor-owned identity.")
        request_id = identity.executor_request_id
        with exclusive(self.paths["project_io_lock"]):
            self._load_epoch()
            if request_id in self._children:
                return False
            if any(
                self._validate_local_path(self._record_path(lane, request_id), must_exist=False)
                for lane in ("requests", "processes", "results")
            ):
                return False
            # The resource API validates the complete identity and also repairs
            # its exact released+provisional crash image. Do not pre-classify:
            # that recoverable pair is deliberately reported as a conflict to
            # read-only callers until the transition is replayed.
            release_executor_offer(self.runtime.root, identity, "claim_offer_not_prepared")
            return classify_executor_offer(self.runtime.root, identity) == "matching_released"

    def reset_ambiguous_claim_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Make one exact current-epoch claim replayable after process absence."""
        if (
            not isinstance(current_request, ProjectIORequest)
            or current_request.request_id != request_id
            or current_request.operation_kind != "scheduler_claim"
        ):
            raise ValueError("claim retry requires the exact scheduler_claim request.")
        with exclusive(self.paths["project_io_lock"]):
            epoch = self._load_epoch()
            if not epoch.active or self._load_request(request_id) != current_request:
                return False
            try:
                process = self._load_process(request_id)
            except FileNotFoundError:
                process = None
            if process is None:
                child = self._children.get(request_id)
                if child is not None:
                    if child.poll() is None:
                        return False
                    self._children.pop(request_id, None)
            elif not self._retire_process_if_settled(process):
                return False
            try:
                result = self._load_result(request_id)
            except FileNotFoundError:
                result = None
            if result is not None:
                if result.request != current_request or result.status != "outcome_unknown":
                    return False
                _durable_unlink(self._record_path("results", request_id))
            return True

    def reset_ambiguous_replayable_request_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay one explicitly authorized request after exact worker absence."""
        if not isinstance(current_request, ProjectIORequest) or current_request.request_id != request_id:
            raise ValueError("retry requires the exact ProjectIORequest identity.")
        operation_kind = current_request.operation_kind
        if operation_kind not in _REPLAYABLE_REQUEST_OPERATION_KINDS:
            raise ValueError(f"operation {operation_kind!r} is not replayable through this entry.")
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind=operation_kind,
        )

    def reset_ambiguous_scheduler_work(self, request: ProjectIORequest) -> bool:
        """Make the same bounded scheduling request replayable after a possible shared write."""
        if request.operation_kind not in SCHEDULER_WORK_OPERATIONS:
            raise ValueError("Expected a ready-index request.")
        return self._reset_ambiguous_request_for_retry(
            request.request_id, request, operation_kind=request.operation_kind
        )

    def resolve_stale_scheduler_launch_authorize(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Retire a definitive result so its binding can revalidate before replay."""
        if current_request.operation_kind != "scheduler_launch_authorize":
            raise ValueError("stale resolution requires scheduler_launch_authorize.")
        result = self.load_result(request_id)
        if result is None or result.status not in {"completed", "fenced"}:
            return False
        # The shared launch identity and active reservation remain intact.
        # A later authorization replays that identity after fresh validation.
        return self._resolve_stale_request(request_id, current_request)

    def reset_ambiguous_scheduler_launch_authorize_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Make one exact fenced launch authorization replayable."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="scheduler_launch_authorize",
        )

    def reset_ambiguous_scheduler_reservation_reconcile_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
    ) -> bool:
        """Replay one exact reservation after its prior worker is known absent."""
        return self._reset_ambiguous_request_for_retry(
            request_id,
            current_request,
            operation_kind="scheduler_reservation_reconcile",
        )

    def resolve_stale_scheduler_reservation_reconcile(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Leave recovery to the next current binding with the same durable reservation."""
        if current_request.operation_kind != "scheduler_reservation_reconcile":
            raise ValueError("stale resolution requires scheduler_reservation_reconcile.")
        return self._resolve_stale_request(request_id, current_request)

    def _reset_ambiguous_request_for_retry(
        self,
        request_id: str,
        current_request: ProjectIORequest,
        *,
        operation_kind: str,
    ) -> bool:
        if (
            not isinstance(current_request, ProjectIORequest)
            or current_request.request_id != request_id
            or current_request.operation_kind != operation_kind
        ):
            raise ValueError(f"retry requires the exact {operation_kind} request.")
        with exclusive(self.paths["project_io_lock"]):
            epoch = self._load_epoch()
            if (
                not epoch.active
                or current_request.executor_epoch != epoch.executor_epoch
                or self._load_request(request_id) != current_request
            ):
                return False
            try:
                process = self._load_process(request_id)
            except FileNotFoundError:
                process = None
            if process is None:
                child = self._children.get(request_id)
                if child is not None:
                    if child.poll() is None:
                        return False
                    self._children.pop(request_id, None)
            elif not self._retire_process_if_settled(process):
                return False
            try:
                result = self._load_result(request_id)
            except FileNotFoundError:
                result = None
            if result is not None:
                if result.request != current_request or result.status != "outcome_unknown":
                    return False
                _durable_unlink(self._record_path("results", request_id))
            return True

    def resolve_stale_request(self, request_id: str, current_request: ProjectIORequest) -> bool:
        """Archive an exact stale request after the private process-absence checks."""
        return self._resolve_stale_request(request_id, current_request)

    def _resolve_stale_request(
        self, request_id: str, current_request: ProjectIORequest, *, blocking: bool = True
    ) -> bool:
        if not isinstance(current_request, ProjectIORequest) or current_request.request_id != request_id:
            raise ValueError("stale resolution requires the exact request identity.")
        with exclusive(self.paths["project_io_lock"], blocking=blocking) as acquired:
            if not acquired:
                return False
            try:
                stored = self._load_request(request_id)
            except FileNotFoundError:
                return True
            if stored != current_request:
                return False
            try:
                process = self._load_process(request_id)
            except FileNotFoundError:
                process = None
            if process is None:
                child = self._children.get(request_id)
                if child is not None:
                    if child.poll() is None:
                        return False
                    self._children.pop(request_id, None)
            elif not self._retire_process_if_settled(process):
                return False
            try:
                result = self._load_result(request_id)
            except FileNotFoundError:
                result = None
            if result is not None and result.request != stored:
                return False
            self._commit_resolution(request_id, "stale", stored, result)
            for lane in ("processes", "results", "requests"):
                _durable_unlink(self._record_path(lane, request_id))
            self._children.pop(request_id, None)
            self._notify_tracker_resolved(request_id, current_request)
            return True

    def _reconcile_single_request_locked(
        self,
        request_id: str,
        epoch: ProjectIOEpoch,
        stored: ProjectIORequest,
        process: ProjectIOProcess | None,
        result: ProjectIOResult | None,
    ) -> tuple[ProjectIOProcess | None, ProjectIOResult | None]:
        """Reconcile only ``request_id`` in O(1) without scanning record directories."""
        worker = self._pool.find(request_id)
        if worker is not None:
            if not epoch.active or worker.epoch != epoch.executor_epoch:
                worker.channel.close()
                self._notify_tracker_invalidated("executor_epoch_changed")
            elif not self._owns_pool_process(worker, process):
                self._abandon_pool_worker(worker)
        if process is None:
            return None, result

        state = inspect_process_identity(process.pid, process.start_time_ticks)
        if worker is not None and not worker.closed:
            if state == _PROCESS_LIVE:
                if self._settle_pool_worker(worker, process, result, epoch):
                    if result is None:
                        try:
                            result = self._load_result(request_id)
                        except FileNotFoundError:
                            result = None
                    return None, result
            else:
                worker.channel.close()
                self._notify_tracker_invalidated("worker_eof_or_exit")
        if state == _PROCESS_UNVERIFIED:
            if process.state not in {"exit_unverified", "stop_targeted"}:
                updated = replace(process, state="exit_unverified")
                self._write_record(
                    self._record_path("processes", request_id),
                    updated.to_dict(),
                    "project_io_process",
                )
                process = updated
            self._notify_tracker_invalidated("process_exit_unverified")
            return process, result
        if state == _PROCESS_LIVE:
            if process.state == "exit_unverified":
                updated = replace(process, state="running")
                self._write_record(
                    self._record_path("processes", request_id),
                    updated.to_dict(),
                    "project_io_process",
                )
                process = updated
            return process, result

        if result is None:
            try:
                result = self._load_result(request_id)
            except FileNotFoundError:
                result = None
        if result is None:
            if stored.operation_kind in _OUTCOME_UNKNOWN_ON_WORKER_EXIT:
                result = ProjectIOResult(
                    request=stored,
                    status="outcome_unknown",
                    reason_code="project_io_outcome_unknown",
                    completed_at=utc_now(),
                    evidence={},
                )
            elif stored.operation_kind in _RETRYABLE_ON_WORKER_EXIT:
                result = ProjectIOResult(
                    request=stored,
                    status="retryable_error",
                    reason_code="project_io_worker_exited_without_result",
                    completed_at=utc_now(),
                    evidence={},
                )
            else:  # pragma: no cover - guarded by the exhaustive partition above.
                raise ProjectIOProtocolError("worker-exit recovery policy is missing.")
            self._write_record(self._record_path("results", request_id), result.to_dict(), "project_io_result")
            self._notify_tracker_invalidated("worker_exited_without_result")
        self._retire_worker_process(request_id, process.pid)
        self._children.pop(request_id, None)
        return None, result

    def consume(self, request_id: str, current_request: ProjectIORequest) -> ProjectIOResult | None:
        """Archive only an exact current result, then durably reclaim transient records."""
        if not isinstance(current_request, ProjectIORequest) or current_request.request_id != request_id:
            raise ValueError("consume requires the exact current typed request identity.")
        with exclusive(self.paths["project_io_lock"]):
            self._reap_pool()
            epoch = self._load_epoch()
            try:
                stored = self._load_request(request_id)
            except FileNotFoundError:
                # A restart/new epoch may already have archived and reclaimed
                # this stale identity. Absence cannot grant authority.
                self._notify_tracker_resolved(request_id, current_request)
                return None
            result: ProjectIOResult | None
            try:
                result = self._load_result(request_id)
            except FileNotFoundError:
                result = None
            try:
                process = self._load_process(request_id)
            except FileNotFoundError:
                process = None
            process, result = self._reconcile_single_request_locked(request_id, epoch, stored, process, result)
            if process is not None:
                # Publication precedes the worker acknowledgment or exit.
                return None

            archived = self._find_resolution(request_id, stored)
            if archived is not None:
                for lane in ("processes", "results", "requests"):
                    _durable_unlink(self._record_path(lane, request_id))
                self._children.pop(request_id, None)
                resolution, archived_result = archived
                epoch = self._load_epoch()
                self._notify_tracker_resolved(request_id, stored)
                return (
                    archived_result
                    if resolution == "consumed"
                    and stored == current_request
                    and stored.executor_epoch == epoch.executor_epoch
                    and epoch.active
                    else None
                )

            epoch = self._load_epoch()
            authority_current = (
                stored == current_request
                and stored.executor_epoch == epoch.executor_epoch
                and epoch.active
                and (result is None or result.request == stored)
            )
            if not authority_current:
                self._commit_resolution(request_id, "stale", stored, result)
                for lane in ("processes", "results", "requests"):
                    _durable_unlink(self._record_path(lane, request_id))
                self._children.pop(request_id, None)
                if not epoch.active or stored.executor_epoch != epoch.executor_epoch:
                    self._notify_tracker_invalidated("executor_epoch_changed")
                self._notify_tracker_resolved(request_id, stored)
                return None
            if result is None or result.status == "outcome_unknown":
                return None
            self._commit_resolution(request_id, "consumed", stored, result)
            self.scan_stalls.observe(stored, result.scan_yield)
            for lane in ("processes", "results", "requests"):
                _durable_unlink(self._record_path(lane, request_id))
            self._children.pop(request_id, None)
            self._notify_tracker_resolved(request_id, stored)
            return result

    def _find_resolution(
        self,
        request_id: str,
        expected_request: ProjectIORequest,
    ) -> tuple[str, ProjectIOResult | None] | None:
        directory = self.paths["project_io_resolved"]
        try:
            metadata = directory.stat(follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
            raise ProjectIOProtocolError("resolved history path is not a locally owned real directory.")
        matches: list[Path] = []
        record_count = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if self._skip_atomic_temporary(entry, _RESOLVED_NAME, discard=True):
                    continue
                record_count += 1
                if record_count > PROJECT_IO_MAX_RESOLVED_RECORDS:
                    raise ProjectIOProtocolError("resolved history exceeds its bounded record limit.")
                match = _RESOLVED_NAME.fullmatch(entry.name)
                if match is None or entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise ProjectIOProtocolError("resolved history contains invalid local evidence.")
                if match.group(2) == request_id:
                    matches.append(directory / entry.name)
        found: tuple[str, ProjectIOResult | None] | None = None
        for path in matches:
            value = self._read_record(path, "project_io_resolution")
            if set(value) != {"project_io_resolution"} or not isinstance(value["project_io_resolution"], dict):
                raise ProjectIOProtocolError("resolved history record is malformed.")
            resolution = value["project_io_resolution"]
            expected_keys = {
                "sequence",
                "request_id",
                "resolution",
                "recorded_at",
                "request_sha256",
                "result",
            }
            if set(resolution) != expected_keys or resolution["request_id"] != request_id:
                raise ProjectIOProtocolError("resolved history identity is malformed.")
            resolution_kind = resolution["resolution"]
            if resolution_kind not in {"consumed", "stale"}:
                raise ProjectIOProtocolError("resolved history has an invalid resolution kind.")
            if resolution["request_sha256"] != _request_digest(expected_request):
                raise ProjectIOProtocolError("resolved history repeats a conflicting request identity.")
            request = expected_request
            result_value = resolution["result"]
            if result_value is None:
                result = None
            else:
                if not isinstance(result_value, dict) or set(result_value) != {
                    "status",
                    "reason_code",
                    "completed_at",
                    "evidence",
                }:
                    raise ProjectIOProtocolError("resolved history result is malformed.")
                result = ProjectIOResult(
                    request=request,
                    status=result_value["status"],
                    reason_code=result_value["reason_code"],
                    completed_at=result_value["completed_at"],
                    evidence=result_value["evidence"],
                )
            if result is not None and result.request != request:
                raise ProjectIOProtocolError("resolved history result does not repeat its exact request.")
            if resolution_kind == "consumed" and (result is None or result.status == "outcome_unknown"):
                raise ProjectIOProtocolError("consumed resolution does not contain its exact result.")
            candidate = (resolution_kind, result)
            if found is not None and found != candidate:
                raise ProjectIOProtocolError("resolved history contains conflicting resolutions.")
            found = candidate
        return found

    def _commit_resolution(
        self,
        request_id: str,
        resolution: str,
        request: ProjectIORequest,
        result: ProjectIOResult | None,
    ) -> None:
        epoch = self._load_epoch()
        sequence = epoch.completion_sequence + 1
        next_epoch = replace(epoch, completion_sequence=sequence)
        self._write_record(self.paths["project_io_epoch"], next_epoch.to_dict(), "project_io_epoch")
        result_payload = result.to_dict()["project_io_result"] if result is not None else None
        record = {
            "project_io_resolution": {
                "sequence": sequence,
                "request_id": request_id,
                "resolution": resolution,
                "recorded_at": utc_now(),
                "request_sha256": _request_digest(request),
                # The request is already stored above. Repeating it inside the
                # result would make a pair of individually valid 64 KiB records
                # impossible to archive within the same bounded record limit.
                "result": (
                    {
                        "status": result.status,
                        "reason_code": result.reason_code,
                        "completed_at": result.completed_at,
                        "evidence": result_payload["evidence"],
                    }
                    if result is not None
                    else None
                ),
            }
        }
        require_json_size(record, max_bytes=PROJECT_IO_MAX_RECORD_BYTES, record_type="project_io_resolution")
        path = self.paths["project_io_resolved"] / f"{sequence:020d}-{request_id}.json"
        atomic_result = atomic_replace(path, record)
        if atomic_result is None:
            raise OSError("durability could not be established for project_io_resolution.")
        self._evict_resolved_history()

    def _evict_resolved_history(self) -> None:
        directory = self.paths["project_io_resolved"]
        entries: list[tuple[int, Path, int]] = []
        total_bytes = 0
        with os.scandir(directory) as scanned:
            for entry in scanned:
                if self._skip_atomic_temporary(entry, _RESOLVED_NAME, discard=True):
                    continue
                if len(entries) >= PROJECT_IO_MAX_RESOLVED_RECORDS + 1:
                    raise ProjectIOProtocolError("resolved history exceeds its bounded record limit.")
                match = _RESOLVED_NAME.fullmatch(entry.name)
                if match is None or entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                    raise ProjectIOProtocolError("resolved history contains invalid local evidence.")
                info = entry.stat(follow_symlinks=False)
                if info.st_uid != os.geteuid() or info.st_nlink != 1:
                    raise ProjectIOProtocolError("resolved history contains foreign file ownership.")
                size = info.st_size
                if size <= 0 or size > PROJECT_IO_MAX_RECORD_BYTES:
                    raise ProjectIOProtocolError("resolved history record has an invalid encoded size.")
                entries.append((int(match.group(1)), directory / entry.name, size))
                total_bytes += size
        entries.sort(key=lambda item: item[0])
        while entries and (
            len(entries) > PROJECT_IO_MAX_RESOLVED_RECORDS or total_bytes > PROJECT_IO_MAX_RESOLVED_BYTES
        ):
            _sequence, path, size = entries.pop(0)
            _durable_unlink(path)
            total_bytes -= size

    def status_view(self) -> dict[str, Any]:
        """Return a read-only, bounded status projection without touching Project roots."""
        if self._reconciliation_unknown:
            return self._unknown_status()
        try:
            epoch = self._load_epoch()
            if epoch is None:
                return self._unknown_status()
            return self._status_from_records(epoch, *self._scan_records())
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
            return self._unknown_status()

    def _has_owned_child_exited(self, request_id: str) -> bool:
        # A zombie retains matching /proc start ticks. Leave reaping to reconciliation.
        child = self._children.get(request_id)
        if child is None:
            return False
        try:
            return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            return True

    def _overdue_since(self, request: ProjectIORequest, now: float, *, has_live_process: bool) -> str | None:
        response = self._idle_guard_response
        if (
            has_live_process
            and request.operation_kind == "idle_decision_guard"
            and (response is None or response[0] != request.request_id)
        ):
            try:
                record = self._read_record(
                    self.paths["project_io_root"] / "idle-guard-response.json", "idle_guard_response"
                )
            except (OSError, ValueError, ProjectIOProtocolError):
                record = {}
            observed_at = record.get("observed_at")
            if (
                record.get("request_id") == request.request_id
                and record.get("executor_epoch") == request.executor_epoch
                and type(observed_at) in (int, float)
                and _timestamp_seconds(request.prepared_at) <= observed_at <= now
            ):
                response = (request.request_id, observed_at)
        if (
            has_live_process
            and request.operation_kind == "idle_decision_guard"
            and response is not None
            and response[0] == request.request_id
        ):
            if now - response[1] <= PROJECT_IO_OVERDUE_SECONDS:
                return None
            return datetime.fromtimestamp(response[1], timezone.utc).isoformat().replace("+00:00", "Z")
        prepared_at = _timestamp_seconds(request.prepared_at)
        return request.prepared_at if now - prepared_at > PROJECT_IO_OVERDUE_SECONDS else None

    def _free_request_slots(
        self,
        epoch: ProjectIOEpoch,
        requests: dict[str, ProjectIORequest],
        processes: dict[str, ProjectIOProcess],
    ) -> int:
        if len(requests) >= PROJECT_IO_CAPACITY:
            return 0
        untracked = self._pool.untracked_slots(epoch.executor_epoch, set(requests), processes)
        return max(0, PROJECT_IO_CAPACITY - len(requests) - untracked)

    def _status_from_records(
        self,
        epoch: ProjectIOEpoch,
        requests: dict[str, ProjectIORequest],
        processes: dict[str, ProjectIOProcess],
        results: dict[str, ProjectIOResult],
        *,
        require_reconciled: bool = False,
    ) -> dict[str, Any]:
        now = time.time()
        active_count = 0
        overdue_times: list[str] = []
        exit_unverified_count = 0
        unreaped_count = 0
        blocking_project_ids: list[str] = []
        unknown = False
        for request_id, request in requests.items():
            abnormal = False
            has_live_process = False
            process = processes.get(request_id)
            if process is not None:
                state = inspect_process_identity(process.pid, process.start_time_ticks)
                if (
                    state == _PROCESS_LIVE
                    and request.operation_kind == "idle_decision_guard"
                    and self._has_owned_child_exited(request_id)
                ):
                    state = _PROCESS_ABSENT
                if state == _PROCESS_LIVE:
                    active_count += 1
                    has_live_process = (
                        process.state == "running" and epoch.active and request.executor_epoch == epoch.executor_epoch
                    )
                    if process.state == "stop_targeted":
                        unreaped_count += 1
                        abnormal = True
                elif state == _PROCESS_UNVERIFIED:
                    exit_unverified_count += 1
                    unknown = True
                    abnormal = True
                    if process.state == "stop_targeted":
                        unreaped_count += 1
                elif state != _PROCESS_ABSENT:
                    raise ProjectIOProtocolError("executor process identity is unverifiable.")
                elif require_reconciled and request_id not in results:
                    unknown = True
                    abnormal = True
            if request_id not in results:
                overdue_since = self._overdue_since(request, now, has_live_process=has_live_process)
                if overdue_since is not None:
                    overdue_times.append(overdue_since)
                    abnormal = True
            if not epoch.active:
                abnormal = True
            if abnormal and request.project_id not in blocking_project_ids:
                if len(blocking_project_ids) >= PROJECT_IO_CAPACITY:
                    continue
                blocking_project_ids.append(request.project_id)
        overdue_count = len(overdue_times)
        if unknown:
            envelope = "unknown"
        elif overdue_count > PROJECT_IO_SUPPORTED_HANG_LIMIT:
            envelope = "exceeded"
        elif not epoch.active or overdue_count > 0 or unreaped_count > 0:
            envelope = "degraded"
        else:
            envelope = "healthy"
        return {
            "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
            "executor_epoch": epoch.executor_epoch,
            "capacity": PROJECT_IO_CAPACITY,
            "active_worker_count": active_count,
            "overdue_worker_count": overdue_count,
            "exit_unverified_worker_count": exit_unverified_count,
            "unreaped_worker_count": unreaped_count,
            "free_slot_count": self._free_request_slots(epoch, requests, processes),
            "supported_hang_limit": PROJECT_IO_SUPPORTED_HANG_LIMIT,
            "envelope": envelope,
            "oldest_overdue_at": min(overdue_times, key=_timestamp_seconds, default=None),
            "blocking_project_ids": blocking_project_ids[:PROJECT_IO_CAPACITY],
        }

    @staticmethod
    def _unknown_status() -> dict[str, Any]:
        return {
            "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
            "executor_epoch": None,
            "capacity": PROJECT_IO_CAPACITY,
            "active_worker_count": 0,
            "overdue_worker_count": 0,
            "exit_unverified_worker_count": 0,
            "unreaped_worker_count": 0,
            "free_slot_count": 0,
            "supported_hang_limit": PROJECT_IO_SUPPORTED_HANG_LIMIT,
            "envelope": "unknown",
            "oldest_overdue_at": None,
            "blocking_project_ids": [],
        }

    def has_unfinished_work(self) -> bool:
        """Return whether validated executor evidence still contains transport work."""
        if self._reconciliation_unknown:
            return True
        try:
            epoch = self._load_epoch()
            if epoch is None or not epoch.active:
                return True
            requests, processes, results = self._scan_records()
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
            return True
        return bool(requests or processes or results)

    def has_ready_result(self) -> bool:
        """Return whether a published result can be consumed without waiting on its worker."""
        try:
            requests, processes, results = self._scan_records()
            epoch = self._load_epoch()
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
            return False
        for request_id in requests.keys() & results.keys():
            if self._has_owned_child_exited(request_id):
                return True
            process = processes.get(request_id)
            if process is None:
                return True
            state = inspect_process_identity(process.pid, process.start_time_ticks)
            if state == _PROCESS_ABSENT:
                return True
            worker = self._pool.find(request_id)
            if (
                state == _PROCESS_LIVE
                and worker is not None
                and not worker.closed
                and self._owns_pool_process(worker, process)
                and self._can_accept_pool_ack(worker, process, results[request_id], epoch)
                and worker.acknowledged(request_id, peek=True) is True
            ):
                return True
        return False

    def fence_epoch(self) -> str:
        """Durably replace the active epoch before controller or worker stop."""
        self._ensure_layout()
        with exclusive(self.paths["project_io_lock"]):
            try:
                current = self._load_epoch()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
                current = None
            if current is not None:
                fenced = replace(current, active=False)
            else:
                fenced = self._next_epoch(active=False)
            self._write_record(self.paths["project_io_epoch"], fenced.to_dict(), "project_io_epoch")
            self._close_pool()
            return fenced.executor_epoch

    def shutdown(self) -> dict[str, Any]:
        """Fence workers, allow bounded graceful exit, signal exact identities, and re-probe."""
        self.fence_epoch()
        status = self.poll()
        if self._workers_drained(status):
            return status
        self._grace_period(PROJECT_IO_STOP_GRACE_SECONDS)
        targets = self._mark_live_workers_stop_targeted()
        for process in targets:
            self._signal_exact_process(process, signal.SIGTERM)
        signaled_pool = self._signal_closed_pool_workers(targets, signal.SIGTERM)
        if targets or signaled_pool:
            self._grace_period(PROJECT_IO_STOP_GRACE_SECONDS)
        targets = self._mark_live_workers_stop_targeted()
        for process in targets:
            self._signal_exact_process(process, signal.SIGKILL)
        self._signal_closed_pool_workers(targets, signal.SIGKILL)
        self.poll()
        return self.status_view()

    def _workers_drained(self, status: dict[str, Any]) -> bool:
        return (
            not self._pool.workers
            and status["envelope"] != "unknown"
            and status["active_worker_count"] == 0
            and status["exit_unverified_worker_count"] == 0
            and status["unreaped_worker_count"] == 0
        )

    def _grace_period(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._workers_drained(self.poll()):
                return
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    def _signal_closed_pool_workers(self, targets: list[ProjectIOProcess], signum: int) -> bool:
        """Signal owned children that have no stop target in the durable process lane."""
        targeted = {process.pid for process in targets}
        signaled = False
        for worker in tuple(self._pool.workers):
            pid = worker.child.pid
            if not worker.closed or pid in targeted:
                continue
            ticks = worker.process.start_time_ticks if worker.process is not None else _process_start_time_ticks(pid)
            if ticks is None or worker.child.poll() is not None:
                continue
            try:
                if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                    continue
            except ChildProcessError:
                continue
            if self._signal_exact_identity(pid, ticks, signum):
                signaled = True
        return signaled

    def _mark_live_workers_stop_targeted(self) -> list[ProjectIOProcess]:
        targets: list[ProjectIOProcess] = []
        try:
            with exclusive(self.paths["project_io_lock"]):
                _requests, processes, _results = self._scan_records()
                for request_id, process in processes.items():
                    state = inspect_process_identity(process.pid, process.start_time_ticks)
                    if state == _PROCESS_LIVE:
                        targeted = replace(process, state="stop_targeted")
                        self._write_record(
                            self._record_path("processes", request_id),
                            targeted.to_dict(),
                            "project_io_process",
                        )
                        targets.append(targeted)
                    elif state == _PROCESS_UNVERIFIED and process.state not in {
                        "exit_unverified",
                        "stop_targeted",
                    }:
                        self._write_record(
                            self._record_path("processes", request_id),
                            replace(process, state="exit_unverified").to_dict(),
                            "project_io_process",
                        )
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, ProjectIOProtocolError):
            return []
        return targets

    @staticmethod
    def _signal_exact_process(process: ProjectIOProcess, signum: int) -> bool:
        return ProjectIOExecutor._signal_exact_identity(process.pid, process.start_time_ticks, signum)

    @staticmethod
    def _signal_exact_identity(pid: int, start_time_ticks: int, signum: int) -> bool:
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            return False
        descriptor: int | None = None
        try:
            descriptor = os.pidfd_open(pid, 0)
            if inspect_process_identity(pid, start_time_ticks) != _PROCESS_LIVE:
                return False
            signal.pidfd_send_signal(descriptor, signum)
            return True
        except (OSError, ProcessLookupError, PermissionError, ValueError):
            return False
        finally:
            if descriptor is not None:
                os.close(descriptor)


def _timestamp_seconds(value: str) -> float:
    return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value).timestamp()


def _claim_offer_identity(request: ProjectIORequest) -> ReservationIdentity:
    offer = request.parameters["offer"]
    return ReservationIdentity.from_record(
        {
            "reservation_id": offer["reservation_id"],
            "acquisition_id": offer["acquisition_id"],
            "project_id": offer["project_id"],
            "shared_root": offer["shared_root"],
            "task_id": offer["task_id"],
            "attempt_id": offer["attempt_id"],
            "fencing_token": offer["fencing_token"],
            "gpu_ids": list(offer["gpu_ids"]) if offer["lane"] == "gpu" else None,
            "cpu_slots": offer["cpu_slots"] if offer["lane"] == "cpu" else None,
            "executor_owner": {
                "executor_epoch": request.executor_epoch,
                "request_id": request.request_id,
                "registration_generation": request.registration_generation,
            },
        }
    )
