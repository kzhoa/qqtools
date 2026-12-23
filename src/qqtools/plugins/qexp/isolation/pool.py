"""Bounded 4-slot ``PooledWorkerPort`` and unified ``ProjectPort`` protocol for ``qexp.isolation``.

Enforces the absolute 4-slot hard cap (``WORKER_SLOT_CAPACITY = 4``), per-binding ``<= 1``
in-flight cap, shared ``validate_port_request()`` verification, single-use ``AdmitSend``
token consumption, cross-restart ``FOREIGN_OCCUPIED`` tracking, and the 4-step bounded
shutdown sequence (``0.5s`` drain + ``2.0s`` ``stop_epoch`` + ``0.5s`` close <= ``3.0s``).
"""

from __future__ import annotations

import math
import signal
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Protocol

from ..kernel import AuthorityStatus, EffectStatus, Epoch, InstanceId, ProjectId, Revision, RuntimeId
from .codec import PROTOCOL_VERSION, SchemaCodec
from .contracts import (
    OPERATION_CONTRACTS,
    BindingKey,
    ContractViolationError,
    EpochMode,
    IsolationReasonCode,
    OperationKind,
    PoolEnvelope,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    RequestEnvelope,
    SlotDiagnostic,
    StopEpochSummary,
    SubmitReceipt,
    validate_port_request,
)
from .sandbox import (
    NORMAL_IDLE_ASSIGN_TIMEOUT_SECONDS,
    SUPPORTED_HANG_LIMIT,
    WORKER_SLOT_CAPACITY,
    EpochFenceStore,
    EpochPublishRunner,
    SlotLockTable,
    SlotState,
    WorkerCommandBuilder,
    WorkerSandbox,
    decode_slot_tag,
)
from .send_gate import AdmitSend

SHUTDOWN_TOTAL_BUDGET_SECONDS: Final[float] = 3.0
_DEFAULT_DRAIN_GRACE_SECONDS: Final[float] = 0.5
_DEFAULT_STOP_EPOCH_BUDGET_SECONDS: Final[float] = 2.0
_CLOSE_REAP_BUDGET_SECONDS: Final[float] = 0.5
_STOP_EPOCH_DRAIN_GRACE_SECONDS: Final[float] = 0.05
_TERM_FRACTION: Final[float] = 0.5
_KILL_FRACTION: Final[float] = 0.8
_POLL_SLEEP_SLICE_SECONDS: Final[float] = 0.005
_SHUTDOWN_MARGIN_SECONDS: Final[float] = 0.05
_STOP_EPOCH_FINALIZE_RESERVE_SECONDS: Final[float] = 0.35

_DEFAULT_CODEC: Final[SchemaCodec] = SchemaCodec()
_DEFAULT_OVERDUE_SECONDS: Final[float] = min(contract.overdue_seconds for contract in OPERATION_CONTRACTS.values())


def _require_nonnegative_finite(value: float, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {result!r}.")
    return result


def _require_positive_finite(value: float, name: str) -> float:
    result = _require_nonnegative_finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {result!r}.")
    return result


def _sleep_bounded(deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return
    time.sleep(min(_POLL_SLEEP_SLICE_SECONDS, remaining))


class ProjectPort(Protocol):
    """Unified project port abstraction (pooled, oneshot, and in-process)."""

    @property
    def current_epoch(self) -> Epoch | None: ...

    def begin_epoch(self) -> Epoch: ...

    def fence_epoch(self) -> tuple[PortEvent[Any], ...]: ...

    def submit(
        self,
        request: PortRequest[Any],
        *,
        gate_token: AdmitSend | None = None,
    ) -> SubmitReceipt: ...

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]: ...

    def poll_interests(self) -> tuple[tuple[int, int], ...]: ...

    def in_flight_bindings(self) -> frozenset[BindingKey]: ...

    def has_unfinished_work(self) -> bool: ...

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot: ...

    def drain_normal_epoch(self, *, grace_seconds: float = 0.5) -> tuple[PortEvent[Any], ...]: ...

    def begin_stop_epoch(self, *, budget_seconds: float = 2.0) -> Epoch: ...

    def end_stop_epoch(self) -> StopEpochSummary: ...

    def close(self) -> PoolHealthSnapshot: ...


class PooledWorkerPort(ProjectPort):
    """Online 4-slot pooled worker implementation of ``ProjectPort`` (zero background threads)."""

    def __init__(
        self,
        runtime_root: Path,
        *,
        runtime_id: RuntimeId,
        owner_instance_id: InstanceId | None = None,
        worker_command_builder: WorkerCommandBuilder | None = None,
        codec: SchemaCodec | None = None,
        max_idle_workers: int = 1,
        overdue_seconds: float | None = None,
        worker_env: Mapping[str, str] | None = None,
        epoch_publish_runner: EpochPublishRunner | None = None,
    ) -> None:
        if type(runtime_id) is not RuntimeId:
            raise TypeError(f"runtime_id must be RuntimeId, got {type(runtime_id).__name__}")
        if owner_instance_id is not None and type(owner_instance_id) is not InstanceId:
            raise TypeError(f"owner_instance_id must be InstanceId or None, got {type(owner_instance_id).__name__}")
        if type(max_idle_workers) is not int or not 0 <= max_idle_workers <= WORKER_SLOT_CAPACITY:
            raise ValueError(
                f"max_idle_workers must be a strict int in [0, {WORKER_SLOT_CAPACITY}], got {max_idle_workers!r}"
            )
        resolved_overdue = (
            _DEFAULT_OVERDUE_SECONDS
            if overdue_seconds is None
            else _require_positive_finite(overdue_seconds, "overdue_seconds")
        )

        self._runtime_root = Path(runtime_root)
        self._runtime_id = runtime_id
        self._owner_instance_id = owner_instance_id
        self._codec = _DEFAULT_CODEC if codec is None else codec
        self._max_idle_workers = max_idle_workers
        self._worker_env = None if worker_env is None else dict(worker_env)

        self._epoch_store = EpochFenceStore(self._runtime_root, codec=self._codec)
        self._epoch_publish_runner = epoch_publish_runner
        self._slot_table = SlotLockTable(self._runtime_root, capacity=WORKER_SLOT_CAPACITY, codec=self._codec)
        self._slots: tuple[WorkerSandbox, ...] = tuple(
            WorkerSandbox(
                slot_index,
                self._runtime_root,
                self._slot_table,
                worker_command_builder=worker_command_builder,
                codec=self._codec,
                overdue_seconds=resolved_overdue,
            )
            for slot_index in range(WORKER_SLOT_CAPACITY)
        )

        self._current_epoch: Epoch | None = None
        self._highest_epoch: int = 0
        self._epoch_active: bool = False
        self._epoch_mode: EpochMode = "normal"

        self._buffered_events: deque[PortEvent[Any]] = deque()
        self._slot_started_mono: dict[int, float] = {}
        self._draining_bindings: dict[int, BindingKey] = {}
        self._blocked_stop_bindings: set[BindingKey] = set()

        self._shutdown_deadline_mono: float | None = None
        self._drain_fence_confirmed: bool = True
        self._stop_fence_confirmed: bool = True
        self._stop_deactivate_confirmed: bool = True
        self._needs_final_fence: bool = False
        self._final_fence_mode: EpochMode = "normal"
        self._stop_owner_unknown: bool = False
        self._stop_epoch_budget_seconds: float | None = None
        self._stop_epoch_started_mono: float | None = None
        self._stop_epoch_deadline_mono: float | None = None
        self._stop_submitted_requests: dict[Any, ProjectId] = {}
        self._stop_published_projects: set[ProjectId] = set()
        self._stop_failed_projects: set[ProjectId] = set()
        self._stuck_slots_before_stop: set[int] = set()

    @property
    def current_epoch(self) -> Epoch | None:
        """Return the current executor ``Epoch``, or ``None`` before ``begin_epoch()``."""
        return self._current_epoch

    @property
    def final_fence_confirmed(self) -> bool:
        """Return True when the latest epoch transition is confirmed on disk."""
        return not self._needs_final_fence

    def _active_io_deadline_mono(self) -> float | None:
        deadlines = [
            value for value in (self._shutdown_deadline_mono, self._stop_epoch_deadline_mono) if value is not None
        ]
        return min(deadlines) if deadlines else None

    def _mint_next_epoch(self, *, deadline_mono: float | None = None) -> Epoch | None:
        if deadline_mono is None:
            existing = self._epoch_store.read()
        else:
            existing, read_ok = self._epoch_store.read_bounded(deadline_mono=deadline_mono)
            if not read_ok:
                return None
        base = self._highest_epoch
        if existing is not None and existing.executor_epoch.value > base:
            base = existing.executor_epoch.value
        next_epoch = Epoch(base + 1)
        self._highest_epoch = next_epoch.value
        return next_epoch

    def _record_event(self, event: PortEvent[Any]) -> None:
        slot_index = event.worker_slot
        if slot_index is not None:
            self._slot_started_mono.pop(slot_index, None)
        project_id = self._stop_submitted_requests.pop(event.request_id, None)
        if project_id is not None:
            if event.authority_status is AuthorityStatus.CURRENT and event.effect_status is EffectStatus.COMMITTED:
                self._stop_published_projects.add(project_id)
            else:
                self._stop_failed_projects.add(project_id)
        self._buffered_events.append(event)

    def _is_tag_identifiable_or_idle(self, raw_tag: bytes) -> bool:
        if not raw_tag:
            return False
        tag = decode_slot_tag(raw_tag, codec=self._codec)
        if tag is None:
            return False
        if tag.binding_key is not None:
            return True
        return (
            tag.phase == "active"
            and tag.host_id is not None
            and tag.boot_id is not None
            and tag.pid_ns is not None
            and tag.pid is not None
            and tag.start_ticks is not None
        )

    def _record_foreign_blocking_binding(self, slot: WorkerSandbox) -> None:
        info = slot.foreign_info
        raw_tag = b"" if info is None else info.raw_tag
        if not raw_tag:
            self._stop_owner_unknown = True
            return
        tag = decode_slot_tag(raw_tag, codec=self._codec)
        if tag is not None and tag.binding_key is not None:
            self._blocked_stop_bindings.add(tag.binding_key)
        elif not self._is_tag_identifiable_or_idle(raw_tag):
            self._stop_owner_unknown = True

    def _refresh_foreign_blocking_state(self) -> None:
        unknown = False
        for slot in self._slots:
            if slot.state is not SlotState.FOREIGN_OCCUPIED:
                continue
            info = slot.foreign_info
            raw_tag = b"" if info is None else info.raw_tag
            if not self._is_tag_identifiable_or_idle(raw_tag):
                unknown = True
                continue
            tag = decode_slot_tag(raw_tag, codec=self._codec)
            if tag is not None and tag.binding_key is not None:
                self._blocked_stop_bindings.add(tag.binding_key)
        self._stop_owner_unknown = unknown

    def begin_epoch(self) -> Epoch:
        """Mint a monotonic normal ``Epoch``, publish ``epoch.json``, and probe all 4 slots."""
        if self._epoch_active and any(
            slot.state not in (SlotState.FREE, SlotState.FOREIGN_OCCUPIED) for slot in self._slots
        ):
            for event in self.fence_epoch():
                self._record_event(event)

        new_epoch = self._mint_next_epoch()
        assert new_epoch is not None
        self._epoch_store.publish(new_epoch, active=True, mode="normal")
        self._current_epoch = new_epoch
        self._epoch_active = True
        self._epoch_mode = "normal"

        self._shutdown_deadline_mono = None
        self._drain_fence_confirmed = True
        self._stop_fence_confirmed = True
        self._stop_deactivate_confirmed = True
        self._needs_final_fence = True
        self._final_fence_mode = "normal"
        self._stop_owner_unknown = False
        self._blocked_stop_bindings.clear()
        self._stuck_slots_before_stop.clear()
        self._stop_epoch_budget_seconds = None
        self._stop_epoch_started_mono = None
        self._stop_epoch_deadline_mono = None
        self._stop_submitted_requests.clear()
        self._stop_published_projects.clear()
        self._stop_failed_projects.clear()

        owned_slots = {
            slot.slot_index: slot.worker_pid
            for slot in self._slots
            if slot.worker_pid is not None and slot.state not in (SlotState.FREE, SlotState.FOREIGN_OCCUPIED)
        }
        probed = self._slot_table.probe_all_slots(owned_slots)
        for slot_index, info in probed.items():
            if info is None:
                continue
            slot = self._slots[slot_index]
            slot.mark_foreign_occupied(info)
            self._slot_started_mono.pop(slot_index, None)
            self._draining_bindings.pop(slot_index, None)
            self._slot_table.terminate_foreign_slot(slot_index, sig=signal.SIGKILL)
        self._slot_table.ensure_all_slot_files()
        self._refresh_foreign_blocking_state()
        return new_epoch

    def fence_epoch(self) -> tuple[PortEvent[Any], ...]:
        """Deactivate the current epoch and signal all non-free owned slots to drain."""
        now = time.monotonic()
        if self._current_epoch is not None:
            self._epoch_store.publish(self._current_epoch, active=False, mode=self._epoch_mode)
            self._needs_final_fence = False
            self._final_fence_mode = self._epoch_mode
        self._epoch_active = False

        events: list[PortEvent[Any]] = []
        reason = IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        for slot in self._slots:
            if slot.state in (SlotState.FREE, SlotState.FOREIGN_OCCUPIED):
                continue
            binding = slot.in_flight_binding
            event = slot.request_drain(
                sig=signal.SIGTERM,
                authority_status=AuthorityStatus.STALE_FENCED,
                reason=reason,
                now_mono=now,
            )
            self._slot_started_mono.pop(slot.slot_index, None)
            if slot.state is SlotState.DRAINING_EXIT and binding is not None:
                self._draining_bindings[slot.slot_index] = binding
            elif slot.state is SlotState.FREE:
                self._draining_bindings.pop(slot.slot_index, None)
            if event is not None:
                events.append(event)
        return tuple(events)

    def submit(
        self,
        request: PortRequest[Any],
        *,
        gate_token: AdmitSend | None = None,
    ) -> SubmitReceipt:
        """Validate, gate, enforce 4-slot cap, and dispatch one request onto a worker slot."""
        if not isinstance(request, PortRequest):
            raise ContractViolationError(
                f"request must be PortRequest, got {type(request).__name__}",
                reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
            )
        contract = OPERATION_CONTRACTS.get(request.operation_kind)
        if contract is None:
            raise ContractViolationError(
                f"Unknown operation_kind: {request.operation_kind!r}",
                reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
            )

        validate_port_request(request, contract=contract, codec=self._codec)

        if contract.requires_send_gate and gate_token is None:
            raise ContractViolationError(
                f"{request.operation_kind.value}: requires a non-None AdmitSend gate_token",
                reason=IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref(),
                operation_kind=request.operation_kind,
            )
        if contract.requires_send_gate and not isinstance(gate_token, AdmitSend):
            raise ContractViolationError(
                f"{request.operation_kind.value}: gate_token must be AdmitSend, got {type(gate_token).__name__}",
                reason=IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref(),
                operation_kind=request.operation_kind,
            )

        now = time.monotonic()
        if self._current_epoch is None or not self._epoch_active:
            raise ContractViolationError(
                "No active executor epoch; call begin_epoch() or begin_stop_epoch() first",
                reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
                operation_kind=request.operation_kind,
            )

        if self._epoch_mode == "stop_epoch":
            if not self._drain_fence_confirmed or not self._stop_fence_confirmed:
                raise ContractViolationError(
                    "stop_epoch fence is unconfirmed; refusing stop-epoch work",
                    reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
                    operation_kind=request.operation_kind,
                )
            is_stop_snapshot = (
                request.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT
                and getattr(request.payload, "stop_snapshot", False) is True
            )
            if not is_stop_snapshot:
                raise ContractViolationError(
                    f"stop_epoch forbids operation {request.operation_kind.value!r} (only stop_snapshot=True allowed)",
                    reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
                    operation_kind=request.operation_kind,
                )
            self._refresh_foreign_blocking_state()
            if self._stop_owner_unknown:
                raise ContractViolationError(
                    "Foreign occupied slot owner is unidentifiable; refusing stop_epoch work",
                    reason=IsolationReasonCode.POOL_SATURATED.to_ref(),
                    operation_kind=request.operation_kind,
                )
            if request.binding_key in self._blocked_stop_bindings:
                raise ContractViolationError(
                    f"Binding {request.binding_key.project_id.value!r} is blocked during stop_epoch",
                    reason=IsolationReasonCode.POOL_SATURATED.to_ref(),
                    operation_kind=request.operation_kind,
                )
            if self._stop_epoch_deadline_mono is not None and now >= self._stop_epoch_deadline_mono:
                raise ContractViolationError(
                    "stop_epoch budget exhausted",
                    reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
                    operation_kind=request.operation_kind,
                )

        if request.binding_key in self.in_flight_bindings():
            raise ContractViolationError(
                f"Binding {request.binding_key.project_id.value!r} already has an in-flight request",
                reason=IsolationReasonCode.POOL_SATURATED.to_ref(),
                operation_kind=request.operation_kind,
            )

        io_deadline_mono = self._active_io_deadline_mono()
        if request.deadline_mono is not None:
            io_deadline_mono = (
                request.deadline_mono if io_deadline_mono is None else min(io_deadline_mono, request.deadline_mono)
            )
        try:
            slot = self._acquire_warm_or_free_slot(request.binding_key, deadline_mono=io_deadline_mono)
        except TimeoutError as exc:
            if self._epoch_mode == "stop_epoch":
                self._stop_failed_projects.add(request.binding_key.project_id)
            raise ContractViolationError(
                str(exc),
                reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
                operation_kind=request.operation_kind,
            ) from exc
        if slot is None:
            raise ContractViolationError(
                f"Worker pool saturated ({WORKER_SLOT_CAPACITY}/{WORKER_SLOT_CAPACITY} slots occupied)",
                reason=IsolationReasonCode.POOL_SATURATED.to_ref(),
                operation_kind=request.operation_kind,
            )

        if contract.requires_send_gate:
            assert gate_token is not None
            gate_token.consume(
                request_id=request.request_id,
                tx_id=request.tx_id,
                executor_epoch=self._current_epoch,
            )

        deadline_remaining_ms: int | None = None
        if request.deadline_mono is not None:
            deadline_remaining_ms = max(1, int((request.deadline_mono - now) * 1000.0))
        if self._epoch_mode == "stop_epoch" and self._stop_epoch_deadline_mono is not None:
            stop_remaining_ms = max(1, int((self._stop_epoch_deadline_mono - now) * 1000.0))
            deadline_remaining_ms = (
                stop_remaining_ms if deadline_remaining_ms is None else min(deadline_remaining_ms, stop_remaining_ms)
            )

        envelope = RequestEnvelope(
            protocol_version=PROTOCOL_VERSION,
            runtime_id=self._runtime_id,
            executor_epoch=self._current_epoch,
            request_id=request.request_id,
            tx_id=request.tx_id,
            operation_kind=request.operation_kind,
            binding_key=request.binding_key,
            canonical_shared_root=request.canonical_shared_root,
            registry_revision=request.registry_revision,
            delegator_principal=request.delegator_principal,
            binding_enabled=request.binding_enabled,
            source_revisions=dict(request.source_revisions),
            deadline_remaining_ms=deadline_remaining_ms,
            payload=request.payload,
        )
        try:
            slot.send_request(envelope, contract=contract, now_mono=now, deadline_mono=io_deadline_mono)
        except TimeoutError as exc:
            if self._epoch_mode == "stop_epoch":
                self._stop_failed_projects.add(request.binding_key.project_id)
            raise ContractViolationError(
                str(exc),
                reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
                operation_kind=request.operation_kind,
            ) from exc
        self._slot_started_mono[slot.slot_index] = now
        if self._epoch_mode == "stop_epoch":
            self._stop_submitted_requests[request.request_id] = request.binding_key.project_id

        return SubmitReceipt(
            request_id=request.request_id,
            tx_id=request.tx_id,
            operation_kind=request.operation_kind,
            binding_key=request.binding_key,
            executor_epoch=self._current_epoch,
            worker_slot=slot.slot_index,
            accepted_at_mono=now,
        )

    def _acquire_warm_or_free_slot(
        self,
        binding_key: BindingKey,
        *,
        deadline_mono: float | None = None,
    ) -> WorkerSandbox | None:
        assert self._current_epoch is not None
        for slot in self._slots:
            if slot.state is SlotState.WARM_IDLE and slot.worker_epoch == self._current_epoch:
                return slot
        for slot in self._slots:
            if slot.state is not SlotState.FREE:
                continue
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                raise TimeoutError("Deadline expired before slot acquisition")
            spawned = slot.spawn(
                executor_epoch=self._current_epoch,
                owner_instance_id=self._owner_instance_id,
                binding_key=binding_key,
                env=self._worker_env,
                deadline_mono=deadline_mono,
            )
            if spawned and slot.state is SlotState.WARM_IDLE:
                return slot
        return None

    def _retire_excess_idle_slots(self, *, now_mono: float) -> None:
        idle_slots = [slot for slot in self._slots if slot.state is SlotState.WARM_IDLE]
        excess = len(idle_slots) - self._max_idle_workers
        if excess <= 0:
            return
        for slot in idle_slots[:excess]:
            slot.request_drain(sig=None, now_mono=now_mono)
            self._slot_started_mono.pop(slot.slot_index, None)
            if slot.state is SlotState.FREE:
                self._draining_bindings.pop(slot.slot_index, None)

    def _poll_slots_once(
        self,
        *,
        now_mono: float | None = None,
        deadline_mono: float | None = None,
        retire_on_complete: bool = False,
    ) -> list[PortEvent[Any]]:
        events: list[PortEvent[Any]] = []
        has_foreign = False
        shared_idle_deadline = (
            deadline_mono if deadline_mono is not None else (time.monotonic() + NORMAL_IDLE_ASSIGN_TIMEOUT_SECONDS)
        )
        for slot in self._slots:
            slot_now = time.monotonic() if now_mono is None else now_mono
            event = slot.poll(
                now_mono=slot_now,
                deadline_mono=deadline_mono,
                idle_assign_deadline_mono=shared_idle_deadline,
                retire_on_complete=retire_on_complete,
            )
            if slot.state is SlotState.FOREIGN_OCCUPIED:
                refreshed = self._slot_table.resolve_slot_info(slot.slot_index)
                if refreshed is None:
                    slot.poll(now_mono=time.monotonic() if now_mono is None else now_mono)
                else:
                    slot.mark_foreign_occupied(refreshed)
                    has_foreign = True
            if slot.state is SlotState.FREE:
                self._slot_started_mono.pop(slot.slot_index, None)
                self._draining_bindings.pop(slot.slot_index, None)
            if event is not None:
                events.append(event)
        if has_foreign or self._stop_owner_unknown:
            self._refresh_foreign_blocking_state()
        self._retire_excess_idle_slots(now_mono=time.monotonic() if now_mono is None else now_mono)
        return events

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]:
        """Advance non-blocking I/O, overdue state, and slot reaping; return up to ``max_events``."""
        if type(max_events) is not int or max_events < 0:
            raise ValueError(f"max_events must be a non-negative strict int, got {max_events!r}")
        for event in self._poll_slots_once(now_mono=now_mono, deadline_mono=self._active_io_deadline_mono()):
            self._record_event(event)

        if max_events == 0 or not self._buffered_events:
            return ()
        count = min(max_events, len(self._buffered_events))
        return tuple(self._buffered_events.popleft() for _ in range(count))

    def poll_interests(self) -> tuple[tuple[int, int], ...]:
        """Return ``(fd, selector_events)`` pairs for all active slot sockets."""
        interests: list[tuple[int, int]] = []
        for slot in self._slots:
            interest = slot.poll_interest()
            if interest is not None:
                interests.append(interest)
        return tuple(interests)

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        """Return the set of ``BindingKey``s currently occupying an active request slot."""
        return frozenset(slot.in_flight_binding for slot in self._slots if slot.in_flight_binding is not None)

    def has_unfinished_work(self) -> bool:
        """Return True if any slot is non-free/non-idle, holds a pending event, or buffered events remain."""
        if self._buffered_events:
            return True
        return any(
            slot.state not in (SlotState.FREE, SlotState.WARM_IDLE) or slot.has_pending_event for slot in self._slots
        )

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
        """Compute exact aggregate health diagnostics across all 4 physical worker slots."""
        now = time.monotonic() if now_mono is None else now_mono
        active_count = 0
        idle_count = 0
        overdue_count = 0
        foreign_count = 0
        unreaped_count = 0
        free_count = 0
        oldest_overdue_mono: float | None = None
        blocking_projects: set[ProjectId] = set()
        diagnostics: list[SlotDiagnostic] = []

        for slot in self._slots:
            diag = slot.diagnostic(now_mono=now)
            diagnostics.append(diag)
            state = slot.state
            if state is SlotState.FREE:
                free_count += 1
            elif state is SlotState.FOREIGN_OCCUPIED:
                foreign_count += 1
                info = slot.foreign_info
                if info is not None and info.raw_tag:
                    tag = decode_slot_tag(info.raw_tag, codec=self._codec)
                    if tag is not None and tag.binding_key is not None:
                        blocking_projects.add(tag.binding_key.project_id)
            elif state is SlotState.WARM_IDLE:
                idle_count += 1
            elif state in (SlotState.SENDING, SlotState.AWAITING_RESPONSE):
                active_count += 1
            elif state is SlotState.OVERDUE:
                active_count += 1
                overdue_count += 1
                started = self._slot_started_mono.get(slot.slot_index)
                if started is None and diag.age_ms is not None:
                    started = now - (diag.age_ms / 1000.0)
                if started is not None and (oldest_overdue_mono is None or started < oldest_overdue_mono):
                    oldest_overdue_mono = started
                if diag.binding_key is not None:
                    blocking_projects.add(diag.binding_key.project_id)
            elif state is SlotState.DRAINING_EXIT:
                unreaped_count += 1
                draining_binding = self._draining_bindings.get(slot.slot_index)
                if draining_binding is not None:
                    blocking_projects.add(draining_binding.project_id)

        if self._needs_final_fence and not self._epoch_active and self._current_epoch is not None:
            envelope: PoolEnvelope = "unknown"
        elif free_count == 0 and (overdue_count + foreign_count + unreaped_count) >= WORKER_SLOT_CAPACITY:
            envelope = "exceeded"
        elif (overdue_count + foreign_count) > 0:
            envelope = "degraded"
        else:
            envelope = "healthy"

        return PoolHealthSnapshot(
            protocol_version=PROTOCOL_VERSION,
            executor_epoch=self._current_epoch,
            epoch_active=self._epoch_active,
            epoch_mode=self._epoch_mode,
            capacity=WORKER_SLOT_CAPACITY,
            supported_hang_limit=SUPPORTED_HANG_LIMIT,
            active_worker_count=active_count,
            idle_worker_count=idle_count,
            overdue_worker_count=overdue_count,
            foreign_occupied_slot_count=foreign_count,
            unreaped_worker_count=unreaped_count,
            buffered_event_count=len(self._buffered_events),
            free_slot_count=free_count,
            envelope=envelope,
            oldest_overdue_mono=oldest_overdue_mono,
            blocking_project_ids=tuple(sorted(blocking_projects, key=lambda pid: pid.value)),
            slot_states=tuple(diagnostics),
        )

    def drain_normal_epoch(self, *, grace_seconds: float = _DEFAULT_DRAIN_GRACE_SECONDS) -> tuple[PortEvent[Any], ...]:
        """Step 1 of bounded shutdown: fence normal epoch, drain owned slots, track stuck bindings."""
        grace = _require_nonnegative_finite(grace_seconds, "grace_seconds")
        started = time.monotonic()
        self._shutdown_deadline_mono = started + SHUTDOWN_TOTAL_BUDGET_SECONDS - _SHUTDOWN_MARGIN_SECONDS
        deadline = min(started + grace, self._shutdown_deadline_mono)
        publish_deadline = min(started + max(grace, 0.75), self._shutdown_deadline_mono)

        emitted: list[PortEvent[Any]] = self._poll_slots_once(
            now_mono=None,
            deadline_mono=self._shutdown_deadline_mono,
            retire_on_complete=True,
        )
        if self._current_epoch is not None:
            _, confirmed = self._epoch_store.publish_bounded(
                self._current_epoch,
                active=False,
                mode="normal",
                deadline_mono=publish_deadline,
                publish_runner=self._epoch_publish_runner,
            )
            self._drain_fence_confirmed = confirmed
            self._needs_final_fence = not confirmed
            self._final_fence_mode = "normal"
        else:
            self._drain_fence_confirmed = True
            self._needs_final_fence = False
            self._final_fence_mode = "normal"
        self._epoch_active = False
        self._epoch_mode = "normal"

        slot_bindings: dict[int, BindingKey] = {}
        for slot in self._slots:
            if slot.state is SlotState.FOREIGN_OCCUPIED:
                self._record_foreign_blocking_binding(slot)
                self._slot_table.terminate_foreign_slot(slot.slot_index, sig=signal.SIGKILL)
                continue
            binding = slot.in_flight_binding
            if binding is not None:
                slot_bindings[slot.slot_index] = binding
            if slot.state is SlotState.OVERDUE and binding is not None:
                self._blocked_stop_bindings.add(binding)

        reason = IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        for slot in self._slots:
            if slot.state in (SlotState.FREE, SlotState.FOREIGN_OCCUPIED):
                continue
            event = slot.request_drain(
                sig=None,
                authority_status=AuthorityStatus.STALE_FENCED,
                reason=reason,
                now_mono=started,
            )
            self._slot_started_mono.pop(slot.slot_index, None)
            if slot.state is SlotState.DRAINING_EXIT and slot.slot_index in slot_bindings:
                self._draining_bindings[slot.slot_index] = slot_bindings[slot.slot_index]
            if event is not None:
                emitted.append(event)

        term_at = started + (grace * _TERM_FRACTION)
        kill_at = started + (grace * _KILL_FRACTION)
        term_sent = False
        kill_sent = False

        while any(slot.state is SlotState.DRAINING_EXIT for slot in self._slots):
            now = time.monotonic()
            for slot in self._slots:
                if slot.state in (SlotState.DRAINING_EXIT, SlotState.FOREIGN_OCCUPIED):
                    slot.poll(now_mono=now)
                    if slot.state is SlotState.FREE:
                        self._draining_bindings.pop(slot.slot_index, None)
            if not any(slot.state is SlotState.DRAINING_EXIT for slot in self._slots):
                break
            if not term_sent and now >= term_at:
                term_sent = True
                for slot in self._slots:
                    if slot.state is SlotState.DRAINING_EXIT:
                        slot.request_drain(sig=signal.SIGTERM, reason=reason, now_mono=now)
                        if slot.state is SlotState.FREE:
                            self._draining_bindings.pop(slot.slot_index, None)
            if not kill_sent and now >= kill_at:
                kill_sent = True
                for slot in self._slots:
                    if slot.state is SlotState.DRAINING_EXIT:
                        slot.request_drain(sig=signal.SIGKILL, reason=reason, now_mono=now)
                        if slot.state is SlotState.FREE:
                            self._draining_bindings.pop(slot.slot_index, None)
            if time.monotonic() >= deadline:
                break
            _sleep_bounded(deadline)

        for slot in self._slots:
            if slot.state is SlotState.DRAINING_EXIT:
                binding = slot_bindings.get(slot.slot_index) or self._draining_bindings.get(slot.slot_index)
                if binding is not None:
                    self._draining_bindings[slot.slot_index] = binding
                    self._blocked_stop_bindings.add(binding)
        return tuple(emitted)

    def begin_stop_epoch(self, *, budget_seconds: float = _DEFAULT_STOP_EPOCH_BUDGET_SECONDS) -> Epoch:
        """Step 2 of bounded shutdown: mint a ``stop_epoch`` leaving stuck slots isolated."""
        budget = _require_positive_finite(budget_seconds, "budget_seconds")
        now = time.monotonic()
        for slot in self._slots:
            if slot.state is SlotState.WARM_IDLE:
                slot.request_drain(sig=None, now_mono=now)
                self._slot_started_mono.pop(slot.slot_index, None)
            elif slot.state is SlotState.FOREIGN_OCCUPIED:
                self._record_foreign_blocking_binding(slot)
            elif slot.state is SlotState.DRAINING_EXIT:
                draining_binding = self._draining_bindings.get(slot.slot_index)
                if draining_binding is not None:
                    self._blocked_stop_bindings.add(draining_binding)

        self._stuck_slots_before_stop = {
            slot.slot_index
            for slot in self._slots
            if slot.state in (SlotState.DRAINING_EXIT, SlotState.FOREIGN_OCCUPIED)
        }

        self._refresh_foreign_blocking_state()
        stop_deadline = now + budget
        if self._shutdown_deadline_mono is not None:
            capped = self._shutdown_deadline_mono - _STOP_EPOCH_FINALIZE_RESERVE_SECONDS
            stop_deadline = min(stop_deadline, capped if capped > now else self._shutdown_deadline_mono)

        if not self._drain_fence_confirmed:
            fallback_epoch = self._current_epoch if self._current_epoch is not None else Epoch(self._highest_epoch + 1)
            self._current_epoch = fallback_epoch
            self._epoch_active = False
            self._epoch_mode = "stop_epoch"
            self._stop_fence_confirmed = False
            self._stop_deactivate_confirmed = False
            self._needs_final_fence = True
            self._final_fence_mode = "normal"
            self._stop_epoch_budget_seconds = budget
            self._stop_epoch_started_mono = now
            self._stop_epoch_deadline_mono = stop_deadline
            self._stop_submitted_requests.clear()
            self._stop_published_projects.clear()
            self._stop_failed_projects.clear()
            return fallback_epoch

        new_epoch = self._mint_next_epoch(deadline_mono=stop_deadline)
        if new_epoch is None:
            fallback_epoch = self._current_epoch if self._current_epoch is not None else Epoch(self._highest_epoch + 1)
            self._current_epoch = fallback_epoch
            self._epoch_active = False
            self._epoch_mode = "stop_epoch"
            self._stop_fence_confirmed = False
            self._stop_deactivate_confirmed = False
            self._stop_epoch_budget_seconds = budget
            self._stop_epoch_started_mono = now
            self._stop_epoch_deadline_mono = stop_deadline
            self._stop_submitted_requests.clear()
            self._stop_published_projects.clear()
            self._stop_failed_projects.clear()
            return fallback_epoch

        _, confirmed = self._epoch_store.publish_bounded(
            new_epoch,
            active=True,
            mode="stop_epoch",
            deadline_mono=stop_deadline,
            publish_runner=self._epoch_publish_runner,
        )
        self._current_epoch = new_epoch
        self._epoch_active = confirmed
        self._epoch_mode = "stop_epoch"
        self._stop_fence_confirmed = confirmed
        self._stop_deactivate_confirmed = True
        self._needs_final_fence = True
        self._final_fence_mode = "stop_epoch"

        self._stop_epoch_budget_seconds = budget
        self._stop_epoch_started_mono = now
        self._stop_epoch_deadline_mono = stop_deadline
        self._stop_submitted_requests.clear()
        self._stop_published_projects.clear()
        self._stop_failed_projects.clear()
        return new_epoch

    def end_stop_epoch(self) -> StopEpochSummary:
        """Step 3 of bounded shutdown: deactivate ``stop_epoch`` and summarize skipped/published projects."""
        if self._current_epoch is None:
            raise RuntimeError("end_stop_epoch() called before begin_stop_epoch()")
        now = time.monotonic()
        stop_epoch = self._current_epoch
        budget = (
            _DEFAULT_STOP_EPOCH_BUDGET_SECONDS
            if self._stop_epoch_budget_seconds is None
            else self._stop_epoch_budget_seconds
        )
        started = now if self._stop_epoch_started_mono is None else self._stop_epoch_started_mono
        elapsed = max(0.0, now - started)

        for event in self._poll_slots_once(
            now_mono=None,
            deadline_mono=self._active_io_deadline_mono(),
            retire_on_complete=True,
        ):
            self._record_event(event)

        if self._drain_fence_confirmed:
            end_publish_deadline = (
                self._shutdown_deadline_mono
                if self._shutdown_deadline_mono is not None
                else (now + _CLOSE_REAP_BUDGET_SECONDS)
            )
            _, deactivate_confirmed = self._epoch_store.publish_bounded(
                stop_epoch,
                active=False,
                mode="stop_epoch",
                deadline_mono=end_publish_deadline,
                publish_runner=self._epoch_publish_runner,
            )
            self._stop_deactivate_confirmed = deactivate_confirmed
            self._needs_final_fence = not deactivate_confirmed
            self._final_fence_mode = "stop_epoch"
        else:
            self._stop_deactivate_confirmed = False
            self._needs_final_fence = True
            self._final_fence_mode = "normal"
        self._epoch_active = False

        pending_at_cutoff = bool(self._stop_submitted_requests)
        for project_id in self._stop_submitted_requests.values():
            self._stop_failed_projects.add(project_id)
        self._stop_submitted_requests.clear()

        reason = IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        for slot in self._slots:
            if slot.slot_index in self._stuck_slots_before_stop:
                continue
            if slot.state in (SlotState.FREE, SlotState.FOREIGN_OCCUPIED):
                continue
            binding = slot.in_flight_binding
            event = slot.request_drain(
                sig=None,
                authority_status=AuthorityStatus.STALE_FENCED,
                reason=reason,
                now_mono=now,
            )
            self._slot_started_mono.pop(slot.slot_index, None)
            if slot.state is SlotState.DRAINING_EXIT and binding is not None:
                self._draining_bindings[slot.slot_index] = binding
            if event is not None:
                self._buffered_events.append(event)

        remaining_budget = max(0.0, (started + budget) - time.monotonic())
        drain_grace = min(_STOP_EPOCH_DRAIN_GRACE_SECONDS, remaining_budget)
        if self._shutdown_deadline_mono is not None:
            drain_grace = min(drain_grace, max(0.0, self._shutdown_deadline_mono - time.monotonic()))
        drain_deadline = time.monotonic() + drain_grace

        while any(
            slot.state is SlotState.DRAINING_EXIT and slot.slot_index not in self._stuck_slots_before_stop
            for slot in self._slots
        ):
            cur = time.monotonic()
            for slot in self._slots:
                if slot.slot_index in self._stuck_slots_before_stop:
                    continue
                if slot.state is SlotState.DRAINING_EXIT:
                    slot.poll(now_mono=cur)
                    if slot.state is SlotState.FREE:
                        self._draining_bindings.pop(slot.slot_index, None)
            if time.monotonic() >= drain_deadline:
                break
            _sleep_bounded(drain_deadline)

        for slot in self._slots:
            if slot.slot_index in self._stuck_slots_before_stop:
                continue
            if slot.state is SlotState.DRAINING_EXIT:
                slot.request_drain(sig=signal.SIGKILL, reason=reason, now_mono=time.monotonic())
                if slot.state is SlotState.FREE:
                    self._draining_bindings.pop(slot.slot_index, None)

        skipped_ids: set[ProjectId] = {binding.project_id for binding in self._blocked_stop_bindings}
        for slot in self._slots:
            if slot.state is SlotState.FOREIGN_OCCUPIED and slot.foreign_info and slot.foreign_info.raw_tag:
                tag = decode_slot_tag(slot.foreign_info.raw_tag, codec=self._codec)
                if tag is not None and tag.binding_key is not None:
                    skipped_ids.add(tag.binding_key.project_id)

        self._refresh_foreign_blocking_state()
        published = tuple(sorted(self._stop_published_projects, key=lambda pid: pid.value))
        failed = tuple(sorted(self._stop_failed_projects - self._stop_published_projects, key=lambda pid: pid.value))
        skipped = tuple(sorted(skipped_ids, key=lambda pid: pid.value))
        stop_deadline_expired = self._stop_epoch_deadline_mono is not None and now >= self._stop_epoch_deadline_mono
        timed_out = (
            (elapsed >= budget)
            or stop_deadline_expired
            or pending_at_cutoff
            or (not self._drain_fence_confirmed)
            or (not self._stop_fence_confirmed)
            or (not self._stop_deactivate_confirmed)
            or self._stop_owner_unknown
        )

        self._epoch_mode = "normal"
        self._stop_epoch_budget_seconds = None
        self._stop_epoch_started_mono = None
        self._stop_epoch_deadline_mono = None
        self._stuck_slots_before_stop.clear()

        return StopEpochSummary(
            executor_epoch=stop_epoch,
            budget_seconds=budget,
            elapsed_seconds=elapsed,
            published_projects=published,
            failed_projects=failed,
            skipped_blocked_projects=skipped,
            timed_out=timed_out,
        )

    def close(self) -> PoolHealthSnapshot:
        """Step 4 of bounded shutdown: release sockets, SIGKILL remaining owned slots, bounded reap."""
        now = time.monotonic()
        deadline = now + _CLOSE_REAP_BUDGET_SECONDS
        if self._shutdown_deadline_mono is not None:
            deadline = max(now, min(deadline, self._shutdown_deadline_mono))

        try:
            try:
                if self._current_epoch is not None and (self._epoch_active or self._needs_final_fence):
                    retry_mode = (
                        self._final_fence_mode
                        if (self._needs_final_fence and not self._epoch_active)
                        else self._epoch_mode
                    )
                    try:
                        _, close_confirmed = self._epoch_store.publish_bounded(
                            self._current_epoch,
                            active=False,
                            mode=retry_mode,
                            deadline_mono=deadline,
                            publish_runner=self._epoch_publish_runner,
                        )
                    except OSError:
                        close_confirmed = False
                    if close_confirmed:
                        self._needs_final_fence = False
                        self._stop_deactivate_confirmed = True
                    else:
                        self._needs_final_fence = True
                        self._final_fence_mode = retry_mode
                self._epoch_active = False
            finally:
                for slot in self._slots:
                    slot.close(sig=signal.SIGKILL)
                    self._slot_started_mono.pop(slot.slot_index, None)
                    if slot.state is SlotState.FREE:
                        self._draining_bindings.pop(slot.slot_index, None)

            while True:
                cur = time.monotonic()
                still_draining = False
                for slot in self._slots:
                    if slot.state is SlotState.DRAINING_EXIT:
                        slot.poll(now_mono=cur)
                        if slot.state is SlotState.FREE:
                            self._draining_bindings.pop(slot.slot_index, None)
                        else:
                            still_draining = True
                    elif slot.state is SlotState.FOREIGN_OCCUPIED:
                        slot.poll(now_mono=cur)
                if not still_draining or time.monotonic() >= deadline:
                    break
                _sleep_bounded(deadline)

            return self.health_snapshot(now_mono=time.monotonic())
        finally:
            self._slot_table.close(deadline_mono=deadline)


__all__ = (
    "SHUTDOWN_TOTAL_BUDGET_SECONDS",
    "PooledWorkerPort",
    "ProjectPort",
)
