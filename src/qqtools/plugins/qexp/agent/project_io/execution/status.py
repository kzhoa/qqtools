"""Pure Executor status projection over sampled runtime facts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, TypedDict

from ..protocol import (
    PROJECT_IO_CAPACITY,
    PROJECT_IO_OVERDUE_SECONDS,
    PROJECT_IO_PROTOCOL_VERSION,
    PROJECT_IO_SUPPORTED_HANG_LIMIT,
)

ProcessIdentityState = Literal["live", "unverified", "absent"]
ExecutorEnvelope = Literal["healthy", "degraded", "exceeded", "unknown"]


class ExecutorStatus(TypedDict):
    """Exact status projection payload returned by ProjectIOExecutor."""

    protocol_version: int
    executor_epoch: str | None
    capacity: int
    active_worker_count: int
    overdue_worker_count: int
    exit_unverified_worker_count: int
    unreaped_worker_count: int
    free_slot_count: int
    supported_hang_limit: int
    envelope: ExecutorEnvelope
    oldest_overdue_at: str | None
    blocking_project_ids: list[str]


@dataclass(frozen=True, slots=True)
class RequestStatusFacts:
    """Immutable per-request facts sampled by the Executor for status projection."""

    request_id: str
    project_id: str
    operation_kind: str
    request_executor_epoch: str
    prepared_at: str
    has_result: bool
    process_identity_state: ProcessIdentityState | None = None
    process_state: str | None = None
    idle_guard_observed_at: float | None = None


@dataclass(frozen=True, slots=True)
class ExecutorStatusFacts:
    """Immutable Executor snapshot passed into pure status projection."""

    executor_epoch: str | None
    epoch_active: bool
    now: float
    requests: tuple[RequestStatusFacts, ...]
    free_slot_count: int
    require_reconciled: bool = False
    capacity: int = PROJECT_IO_CAPACITY
    overdue_seconds: float = PROJECT_IO_OVERDUE_SECONDS
    supported_hang_limit: int = PROJECT_IO_SUPPORTED_HANG_LIMIT
    protocol_version: int = PROJECT_IO_PROTOCOL_VERSION


def timestamp_seconds(value: str) -> float:
    """Parse an ISO-8601 timestamp string into UTC epoch seconds."""
    return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value).timestamp()


def unknown_executor_status(
    *,
    protocol_version: int = PROJECT_IO_PROTOCOL_VERSION,
    capacity: int = PROJECT_IO_CAPACITY,
    supported_hang_limit: int = PROJECT_IO_SUPPORTED_HANG_LIMIT,
) -> ExecutorStatus:
    """Return the canonical unknown-envelope status payload."""
    return {
        "protocol_version": protocol_version,
        "executor_epoch": None,
        "capacity": capacity,
        "active_worker_count": 0,
        "overdue_worker_count": 0,
        "exit_unverified_worker_count": 0,
        "unreaped_worker_count": 0,
        "free_slot_count": 0,
        "supported_hang_limit": supported_hang_limit,
        "envelope": "unknown",
        "oldest_overdue_at": None,
        "blocking_project_ids": [],
    }


def _overdue_since(
    request: RequestStatusFacts,
    now: float,
    *,
    has_live_process: bool,
    overdue_seconds: float,
) -> str | None:
    if (
        has_live_process
        and request.operation_kind == "idle_decision_guard"
        and request.idle_guard_observed_at is not None
    ):
        if now - request.idle_guard_observed_at <= overdue_seconds:
            return None
        return datetime.fromtimestamp(request.idle_guard_observed_at, timezone.utc).isoformat().replace("+00:00", "Z")
    prepared_at = timestamp_seconds(request.prepared_at)
    return request.prepared_at if now - prepared_at > overdue_seconds else None


def project_executor_status(facts: ExecutorStatusFacts) -> ExecutorStatus:
    """Project an ExecutorStatus from sampled facts without performing I/O or reading clocks."""
    if facts.executor_epoch is None:
        return unknown_executor_status(
            protocol_version=facts.protocol_version,
            capacity=facts.capacity,
            supported_hang_limit=facts.supported_hang_limit,
        )

    active_count = 0
    overdue_times: list[str] = []
    exit_unverified_count = 0
    unreaped_count = 0
    blocking_project_ids: list[str] = []
    unknown = False

    for request in facts.requests:
        abnormal = False
        has_live_process = False
        if request.process_identity_state is not None:
            if request.process_identity_state == "live":
                active_count += 1
                has_live_process = (
                    request.process_state == "running"
                    and facts.epoch_active
                    and request.request_executor_epoch == facts.executor_epoch
                )
                if request.process_state == "stop_targeted":
                    unreaped_count += 1
                    abnormal = True
            elif request.process_identity_state == "unverified":
                exit_unverified_count += 1
                unknown = True
                abnormal = True
                if request.process_state == "stop_targeted":
                    unreaped_count += 1
            elif request.process_identity_state == "absent":
                if facts.require_reconciled and not request.has_result:
                    unknown = True
                    abnormal = True
            else:
                raise ValueError(f"Unsupported process_identity_state: {request.process_identity_state!r}")

        if not request.has_result:
            overdue_since = _overdue_since(
                request,
                facts.now,
                has_live_process=has_live_process,
                overdue_seconds=facts.overdue_seconds,
            )
            if overdue_since is not None:
                overdue_times.append(overdue_since)
                abnormal = True

        if not facts.epoch_active:
            abnormal = True

        if abnormal and request.project_id not in blocking_project_ids:
            if len(blocking_project_ids) >= facts.capacity:
                continue
            blocking_project_ids.append(request.project_id)

    overdue_count = len(overdue_times)
    if unknown:
        envelope: ExecutorEnvelope = "unknown"
    elif overdue_count > facts.supported_hang_limit:
        envelope = "exceeded"
    elif not facts.epoch_active or overdue_count > 0 or unreaped_count > 0:
        envelope = "degraded"
    else:
        envelope = "healthy"

    return {
        "protocol_version": facts.protocol_version,
        "executor_epoch": facts.executor_epoch,
        "capacity": facts.capacity,
        "active_worker_count": active_count,
        "overdue_worker_count": overdue_count,
        "exit_unverified_worker_count": exit_unverified_count,
        "unreaped_worker_count": unreaped_count,
        "free_slot_count": facts.free_slot_count,
        "supported_hang_limit": facts.supported_hang_limit,
        "envelope": envelope,
        "oldest_overdue_at": min(overdue_times, key=timestamp_seconds, default=None),
        "blocking_project_ids": blocking_project_ids[: facts.capacity],
    }
