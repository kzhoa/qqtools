"""Write-through turn tracker for Project I/O admission and executor state."""

from __future__ import annotations

from collections.abc import Callable, Collection
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from .admission import ProjectIOAdmission
from .arbiter import BindingOwner
from .execution.status import timestamp_seconds
from .executor import ProjectIOExecutor
from .protocol import PROJECT_IO_CAPACITY, ProjectIORequest


def _cleanup_after_failure(primary: BaseException, stage: str, cleanup: Callable[[], None]) -> None:
    try:
        cleanup()
    except BaseException as secondary:
        if secondary is not primary:
            primary.add_note(f"{stage} failed: {type(secondary).__name__}: {secondary}")
            for note in getattr(secondary, "__notes__", ()):
                primary.add_note(note)


@contextmanager
def turn_cleanup(stage: str, cleanup: Callable[[], None]) -> Iterator[None]:
    """Run cleanup exactly once without masking a failure in the turn."""
    try:
        yield
    except BaseException as primary:
        _cleanup_after_failure(primary, stage, cleanup)
        raise
    else:
        cleanup()


def _owners(requests: tuple[ProjectIORequest, ...]) -> set[BindingOwner]:
    return {(r.runtime_id, r.project_id, r.registration_generation) for r in requests}


def _free_slots(status: dict[str, Any], count: int) -> int:
    if (
        status["envelope"] == "unknown"
        or not isinstance(status.get("executor_epoch"), str)
        or not status["executor_epoch"]
        or status["overdue_worker_count"] > status["supported_hang_limit"]
    ):
        return 0
    remaining = max(0, status["capacity"] - count)
    available = status.get("free_slot_count", remaining)
    if type(available) is not int:
        raise ValueError("free_slot_count must be an integer.")
    return min(remaining, available)


@dataclass(slots=True)
class TurnSnapshot:
    """In-memory indexed occupancy and unresolved requests for an active turn."""

    status: dict[str, Any]
    unresolved_by_id: dict[str, ProjectIORequest]
    pending_since: dict[str, float]
    invalidated: bool = False


class WriteThroughTurnTracker:
    """Coordinate turn-scoped executor snapshot caching with 4-point invalidation.

    1. Turn entry: first healthy producer poll performs one full
       ``executor.admission_snapshot(replay_archives=True)`` disk scan.
    2. Parent mutations: ``prepare_*`` / ``start`` / ``consume`` / ``resolve_stale_*``
       write through membership, timing and conservative free capacity.
    3. External changes: any observation of ``envelope == "unknown"``, an
       ``executor_epoch`` change, or an unexpected worker socket EOF/exit/hang
       immediately invalidates the cached snapshot and triggers a fresh scan.
    4. Turn commit boundary: right before ``admission.finish()``, one final
       ``force_poll=True`` scan reconciles asynchronous worker exits.
    """

    def __init__(
        self,
        executor: ProjectIOExecutor,
        *,
        admission: ProjectIOAdmission,
        on_first_healthy_poll: Callable[[dict[str, Any], tuple[ProjectIORequest, ...], set[BindingOwner]], None],
        on_active_poll: Callable[[str, set[BindingOwner]], None],
        on_turn_exit: Callable[[dict[str, Any] | None], None],
    ) -> None:
        self.executor = executor
        self.admission = admission
        self._on_first_healthy_poll = on_first_healthy_poll
        self._on_active_poll = on_active_poll
        self._on_turn_exit = on_turn_exit

        self._admission_scope_active = False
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
    def needs_successor_turn(self) -> bool:
        return self._needs_successor_turn

    @property
    def started_requests(self) -> set[str]:
        return self._started_requests

    @property
    def has_pending_admission(self) -> bool:
        return self.admission.pending_count > 0 or self.admission.has_deferred_work or self._needs_successor_turn

    @contextmanager
    def admission_turn(self) -> Iterator[None]:
        """Open one turn scope, closing with a final boundary scan before grants."""
        if self._admission_scope_active:
            yield
            return

        self._admission_scope_active = True
        self._needs_successor_turn = False
        self._snapshot = None
        snapshot_admission_status: dict[str, Any] | None = None
        try:
            with turn_cleanup("Turn exit", lambda: self._on_turn_exit(snapshot_admission_status)):
                try:
                    yield
                    if self.admission.active:
                        status, unresolved = self.poll(force_poll=True)
                        epoch = status["executor_epoch"]
                        if epoch is not None:
                            current_request_ids = {request.request_id for request in unresolved}
                            self._needs_successor_turn = bool(self._initial_request_ids - current_request_ids)
                        blocked = _owners(unresolved)
                        free_slots = _free_slots(status, len(unresolved))
                except BaseException as primary:
                    if self.admission.active:
                        _cleanup_after_failure(
                            primary,
                            "Admission abort",
                            lambda: self.admission.finish(blocked=(), free_slots=0, failed=True),
                        )
                    raise
                else:
                    if self.admission.active:
                        self.admission.finish(blocked=blocked, free_slots=free_slots)
                        snapshot_admission_status = status
        finally:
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
        ):
            has_external_change = getattr(self.executor, "has_external_turn_change", None)
            if not callable(has_external_change) or not has_external_change(
                self._snapshot.status["executor_epoch"],
                pending_since=self._snapshot.pending_since,
                snapshot_overdue_count=self._snapshot.status.get("overdue_worker_count", 0),
            ):
                return dict(self._snapshot.status), self.unresolved_requests()
            self._snapshot.invalidated = True

        pending_since: dict[str, float] = {}
        status, unresolved = self.executor.admission_snapshot(
            replay_archives=force_poll or not self.admission.active, pending_since=pending_since
        )
        epoch = status.get("executor_epoch")
        if status["envelope"] == "unknown" or not isinstance(epoch, str) or not epoch:
            self._snapshot = None
            return status, unresolved

        blocked = _owners(unresolved)
        unresolved_by_id = {request.request_id: request for request in unresolved}
        cached_status = dict(status)
        cached_status["free_slot_count"] = _free_slots(status, len(unresolved))
        self._snapshot = TurnSnapshot(
            status=cached_status, unresolved_by_id=unresolved_by_id, pending_since=pending_since
        )
        self._observed_executor_epoch = epoch

        if self.admission.active:
            self._on_active_poll(epoch, blocked)
        else:
            self._initial_request_ids = set(unresolved_by_id)
            self._on_first_healthy_poll(status, unresolved, blocked)
        return status, unresolved

    def unresolved_requests(self) -> tuple[ProjectIORequest, ...]:
        """Return sorted unresolved requests from the active turn or re-poll if invalidated."""
        if self._snapshot is None or self._snapshot.invalidated:
            _, unresolved = self.poll()
            return unresolved
        return tuple(sorted(self._snapshot.unresolved_by_id.values(), key=lambda request: request.request_id))

    def invalidate(self, _reason: str = "external_change") -> None:
        """Immediately mark cached occupancy invalid so the next poll re-scans disk."""
        if self._snapshot is not None:
            self._snapshot.invalidated = True

    def on_prepared(self, request: ProjectIORequest) -> None:
        """Write through a newly prepared request into the active turn snapshot."""
        snapshot = self._snapshot
        if snapshot is None or snapshot.invalidated:
            return
        if request.executor_epoch != snapshot.status["executor_epoch"]:
            snapshot.invalidated = True
            return
        if request.request_id in snapshot.unresolved_by_id:
            return
        snapshot.unresolved_by_id[request.request_id] = request
        snapshot.pending_since[request.request_id] = timestamp_seconds(request.prepared_at)
        if snapshot.status["free_slot_count"] > 0:
            snapshot.status["free_slot_count"] -= 1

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
        if request.executor_epoch != snapshot.status["executor_epoch"]:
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
        snapshot = self._snapshot
        if snapshot is not None and request_id in snapshot.unresolved_by_id:
            if snapshot.unresolved_by_id[request_id] != request:
                return
        self._started_requests.discard(request_id)
        if snapshot is None or snapshot.invalidated:
            return
        removed = snapshot.unresolved_by_id.pop(request_id, None)
        if removed is None:
            return
        snapshot.pending_since.pop(request_id, None)
        if snapshot.status.get("envelope") != "unknown" and snapshot.status.get(
            "overdue_worker_count", 0
        ) <= snapshot.status.get("supported_hang_limit", 0):
            capacity = snapshot.status.get("capacity", PROJECT_IO_CAPACITY)
            snapshot.status["free_slot_count"] = min(
                capacity - len(snapshot.unresolved_by_id), snapshot.status["free_slot_count"] + 1
            )
