"""Write-through turn tracker for Project I/O admission and executor state."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from .admission import ProjectIOAdmission
from .arbiter import BindingOwner
from .executor import ProjectIOExecutor
from .protocol import PROJECT_IO_CAPACITY, ProjectIORequest


@dataclass(slots=True)
class TurnSnapshot:
    """In-memory indexed occupancy and unresolved requests for an active turn."""

    status: dict[str, Any]
    unresolved_by_id: dict[str, ProjectIORequest]
    unresolved_by_kind: dict[str, list[ProjectIORequest]]
    blocked: set[BindingOwner]
    free_slots: int
    epoch: str | None
    invalidated: bool = False


class WriteThroughTurnTracker:
    """Coordinate turn-scoped executor snapshot caching with 4-point invalidation.

    1. Turn entry: first healthy producer poll performs one full
       ``executor.admission_snapshot(replay_archives=True)`` disk scan.
    2. Parent mutations: ``prepare_*`` / ``start`` / ``consume`` / ``resolve_stale_*``
       write through to ``unresolved_by_id``, ``unresolved_by_kind``, ``blocked``,
       and ``free_slots`` in memory without re-scanning ``requests/`` and ``processes/``.
    3. External changes: any observation of ``envelope == "unknown"``, an
       ``executor_epoch`` change, or an unexpected worker socket EOF/exit/hang
       immediately invalidates the cached snapshot and triggers a fresh scan.
    4. Turn commit boundary: right before ``admission.finish()``, one final
       ``force_poll=True`` scan reconciles asynchronous worker exits.
    """

    def __init__(
        self,
        runtime: Any,
        executor: ProjectIOExecutor,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        admission: ProjectIOAdmission | None = None,
        on_first_healthy_poll: Callable[[dict[str, Any], tuple[ProjectIORequest, ...], set[BindingOwner], int], None]
        | None = None,
        on_active_poll: Callable[[str, set[BindingOwner]], None] | None = None,
        on_commit_boundary: Callable[[dict[str, Any], tuple[ProjectIORequest, ...]], None] | None = None,
        on_turn_exit: Callable[[dict[str, Any] | None], None] | None = None,
    ) -> None:
        self.runtime = runtime
        self.executor = executor
        self.admission = admission or ProjectIOAdmission(monotonic=monotonic)
        self._on_first_healthy_poll = on_first_healthy_poll
        self._on_active_poll = on_active_poll
        self._on_commit_boundary = on_commit_boundary
        self._on_turn_exit = on_turn_exit

        self._admission_scope_active = False
        self._final_healthy_executor_epoch: str | None = None
        self._initial_request_ids: set[str] = set()
        self._needs_successor_turn = False
        self._observed_executor_epoch: str | None = None
        self._started_requests: set[str] = set()
        self._snapshot: TurnSnapshot | None = None

        attach = getattr(executor, "attach_turn_tracker", None)
        if callable(attach):
            attach(self)

    @property
    def active(self) -> bool:
        """Whether a turn snapshot is open and currently valid in memory."""
        return self._admission_scope_active and self._snapshot is not None and not self._snapshot.invalidated

    @property
    def scope_active(self) -> bool:
        return self._admission_scope_active

    @property
    def observed_executor_epoch(self) -> str | None:
        return self._observed_executor_epoch

    @observed_executor_epoch.setter
    def observed_executor_epoch(self, value: str | None) -> None:
        self._observed_executor_epoch = value

    @property
    def final_healthy_executor_epoch(self) -> str | None:
        return self._final_healthy_executor_epoch

    @property
    def needs_successor_turn(self) -> bool:
        return self._needs_successor_turn

    @property
    def started_requests(self) -> set[str]:
        return self._started_requests

    @property
    def has_pending_admission(self) -> bool:
        return self.admission.pending_count > 0 or self.admission.has_deferred_work or self._needs_successor_turn

    def set_callbacks(
        self,
        *,
        on_first_healthy_poll: Callable[[dict[str, Any], tuple[ProjectIORequest, ...], set[BindingOwner], int], None]
        | None = None,
        on_active_poll: Callable[[str, set[BindingOwner]], None] | None = None,
        on_commit_boundary: Callable[[dict[str, Any], tuple[ProjectIORequest, ...]], None] | None = None,
        on_turn_exit: Callable[[dict[str, Any] | None], None] | None = None,
    ) -> None:
        self._on_first_healthy_poll = on_first_healthy_poll
        self._on_active_poll = on_active_poll
        self._on_commit_boundary = on_commit_boundary
        self._on_turn_exit = on_turn_exit

    @contextmanager
    def admission_turn(self) -> Iterator[None]:
        """Open one turn scope, closing with a final boundary scan before grants."""
        if self._admission_scope_active:
            yield
            return

        self._admission_scope_active = True
        self._final_healthy_executor_epoch = None
        self._needs_successor_turn = False
        self._snapshot = None
        final_healthy_epoch = None
        snapshot_admission_status: dict[str, Any] | None = None
        try:
            try:
                yield
                if self.admission.active:
                    status, unresolved = self.poll(force_poll=True)
                    if self._on_commit_boundary is not None:
                        self._on_commit_boundary(status, unresolved)
                    epoch = status["executor_epoch"]
                    if epoch is not None:
                        current_request_ids = {request.request_id for request in unresolved}
                        self._needs_successor_turn = bool(self._initial_request_ids - current_request_ids)
                    if isinstance(epoch, str) and epoch and status["envelope"] == "healthy":
                        final_healthy_epoch = epoch
            except BaseException:
                if self.admission.active:
                    self.admission.finish(failed=True)
                raise
            else:
                if self.admission.active:
                    self.admission.finish()
                    snapshot_admission_status = status
                    self._final_healthy_executor_epoch = final_healthy_epoch
        finally:
            if self._on_turn_exit is not None:
                self._on_turn_exit(snapshot_admission_status)
            self._admission_scope_active = False
            self._snapshot = None
            self._initial_request_ids.clear()

    def poll(self, *, force_poll: bool = False) -> tuple[dict[str, Any], tuple[ProjectIORequest, ...]]:
        """Return cached turn state when valid, or perform a fail-closed disk snapshot."""
        if (
            not force_poll
            and self.admission.active
            and self._snapshot is not None
            and not self._snapshot.invalidated
            and self._snapshot.status.get("envelope") != "unknown"
            and isinstance(self._snapshot.epoch, str)
        ):
            has_external_change = getattr(self.executor, "has_external_turn_change", None)
            if not callable(has_external_change) or not has_external_change(
                self._snapshot.epoch,
                tracked_requests=self._snapshot.unresolved_by_id,
                snapshot_overdue_count=self._snapshot.status.get("overdue_worker_count", 0),
            ):
                return dict(self._snapshot.status), self.unresolved_requests()
            self._snapshot.invalidated = True

        status, unresolved = self.executor.admission_snapshot(replay_archives=force_poll or not self.admission.active)
        blocked = {(request.runtime_id, request.project_id, request.registration_generation) for request in unresolved}
        free_slots = max(0, status["capacity"] - len(unresolved))
        if isinstance(status.get("free_slot_count"), int):
            free_slots = min(free_slots, status["free_slot_count"])
        if status["envelope"] == "unknown" or status["overdue_worker_count"] > status["supported_hang_limit"]:
            free_slots = 0

        epoch = status.get("executor_epoch")
        if status.get("envelope") == "unknown" or not isinstance(epoch, str):
            self._snapshot = None
            if self.admission.active:
                self.admission.refresh_capacity(blocked=blocked, free_slots=0)
            return status, unresolved

        unresolved_by_id = {request.request_id: request for request in unresolved}
        unresolved_by_kind: dict[str, list[ProjectIORequest]] = {}
        for request in unresolved:
            unresolved_by_kind.setdefault(request.operation_kind, []).append(request)

        cached_status = dict(status)
        cached_status["free_slot_count"] = free_slots
        self._snapshot = TurnSnapshot(
            status=cached_status,
            unresolved_by_id=unresolved_by_id,
            unresolved_by_kind=unresolved_by_kind,
            blocked=set(blocked),
            free_slots=free_slots,
            epoch=epoch,
            invalidated=False,
        )
        self._observed_executor_epoch = epoch

        if self.admission.active:
            if self._on_active_poll is not None:
                self._on_active_poll(epoch, blocked)
            self.admission.refresh_capacity(blocked=blocked, free_slots=free_slots)
            return status, unresolved

        self._initial_request_ids = set(unresolved_by_id)
        if self._on_first_healthy_poll is not None:
            self._on_first_healthy_poll(status, unresolved, blocked, free_slots)
        return status, unresolved

    def unresolved_requests(self) -> tuple[ProjectIORequest, ...]:
        """Return sorted unresolved requests from the active turn or re-poll if invalidated."""
        if self._snapshot is None or self._snapshot.invalidated:
            _, unresolved = self.poll()
            return unresolved
        return tuple(sorted(self._snapshot.unresolved_by_id.values(), key=lambda request: request.request_id))

    def unresolved_for_kind(self, operation_kind: str) -> tuple[ProjectIORequest, ...]:
        """Return indexed unresolved requests for ``operation_kind``."""
        if self._snapshot is None or self._snapshot.invalidated:
            self.poll()
        if self._snapshot is None:
            return ()
        return tuple(self._snapshot.unresolved_by_kind.get(operation_kind, ()))

    def invalidate(self, _reason: str = "external_change") -> None:
        """Immediately mark cached occupancy invalid so the next poll re-scans disk."""
        if self._snapshot is not None:
            self._snapshot.invalidated = True

    def on_prepared(self, request: ProjectIORequest) -> None:
        """Write through a newly prepared request into the active turn snapshot."""
        snapshot = self._snapshot
        if snapshot is None or snapshot.invalidated:
            return
        if request.executor_epoch != snapshot.epoch:
            snapshot.invalidated = True
            return
        if request.request_id in snapshot.unresolved_by_id:
            return
        snapshot.unresolved_by_id[request.request_id] = request
        snapshot.unresolved_by_kind.setdefault(request.operation_kind, []).append(request)
        snapshot.blocked.add((request.runtime_id, request.project_id, request.registration_generation))
        if snapshot.free_slots > 0:
            snapshot.free_slots -= 1
        snapshot.status["free_slot_count"] = snapshot.free_slots
        if self.admission.active and not self.admission.draining:
            self.admission.refresh_capacity(blocked=snapshot.blocked, free_slots=snapshot.free_slots)

    def on_started(
        self,
        request: ProjectIORequest,
        *,
        active_request_ids: Collection[str] | None = None,
    ) -> None:
        """Write through a worker start, invalidating if disk membership diverged."""
        snapshot = self._snapshot
        if snapshot is None or snapshot.invalidated:
            return
        if request.executor_epoch != snapshot.epoch:
            snapshot.invalidated = True
            return
        if active_request_ids is not None:
            expected_ids = set(snapshot.unresolved_by_id) | {request.request_id}
            if set(active_request_ids) != expected_ids:
                snapshot.invalidated = True
                return
        self._started_requests.add(request.request_id)
        if request.request_id not in snapshot.unresolved_by_id:
            self.on_prepared(request)

    def on_resolved(self, request_id: str, request: ProjectIORequest) -> None:
        """Write through a consumed or stale-resolved request, freeing its slot in memory."""
        self._started_requests.discard(request_id)
        snapshot = self._snapshot
        if snapshot is None or snapshot.invalidated:
            return
        removed = snapshot.unresolved_by_id.pop(request_id, None)
        if removed is None:
            return
        kind_list = snapshot.unresolved_by_kind.get(removed.operation_kind)
        if kind_list is not None:
            snapshot.unresolved_by_kind[removed.operation_kind] = [
                item for item in kind_list if item.request_id != request_id
            ]
            if not snapshot.unresolved_by_kind[removed.operation_kind]:
                snapshot.unresolved_by_kind.pop(removed.operation_kind, None)
        snapshot.blocked = {
            (item.runtime_id, item.project_id, item.registration_generation)
            for item in snapshot.unresolved_by_id.values()
        }
        if snapshot.status.get("envelope") != "unknown" and snapshot.status.get(
            "overdue_worker_count", 0
        ) <= snapshot.status.get("supported_hang_limit", 0):
            capacity = snapshot.status.get("capacity", PROJECT_IO_CAPACITY)
            snapshot.free_slots = min(capacity - len(snapshot.unresolved_by_id), snapshot.free_slots + 1)
            snapshot.status["free_slot_count"] = snapshot.free_slots
        if self.admission.active and not self.admission.draining:
            self.admission.refresh_capacity(blocked=snapshot.blocked, free_slots=snapshot.free_slots)
