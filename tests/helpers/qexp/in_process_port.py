"""Test-only in-process ``ProjectPort`` reusing ``isolation.worker`` fenced dispatch."""

from __future__ import annotations

import contextvars
import math
import os
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

from qqtools.plugins.qexp.isolation.codec import PROTOCOL_VERSION, SchemaCodec
from qqtools.plugins.qexp.isolation.contracts import (
    OPERATION_CONTRACTS,
    BindingKey,
    ContractViolationError,
    EpochMode,
    IsolationReasonCode,
    OperationContract,
    OperationKind,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    RequestEnvelope,
    ResponseEnvelope,
    SlotDiagnostic,
    StopEpochSummary,
    SubmitReceipt,
    validate_port_request,
)
from qqtools.plugins.qexp.isolation.pool import ProjectPort
from qqtools.plugins.qexp.isolation.sandbox import (
    SUPPORTED_HANG_LIMIT,
    WORKER_SLOT_CAPACITY,
    EpochFenceRecord,
    EpochFenceStore,
    SlotState,
    is_operation_mutating,
    max_request_frame_bytes,
    max_response_frame_bytes,
)
from qqtools.plugins.qexp.isolation.send_gate import AdmitSend
from qqtools.plugins.qexp.isolation.worker import (
    BindingAuthorityGuard,
    ExecutorEpochFenced,
    FrozenHandlerRegistry,
    WorkerMutationFence,
    build_work_budget,
    build_worker_actor,
    dispatch_handler_fenced,
    encode_response_envelope,
)
from qqtools.plugins.qexp.kernel import (
    AuthorityStatus,
    EffectStatus,
    Epoch,
    MachineName,
    ProjectId,
    ReasonRef,
    RuntimeId,
    ValidationError,
)
from qqtools.plugins.qexp.storage.os_env import observe_process_identity

_DEFAULT_CODEC: Final[SchemaCodec] = SchemaCodec()
_DEFAULT_RUNTIME_ID: Final[RuntimeId] = RuntimeId("0" * 64)
_DEFAULT_MACHINE_NAME: Final[MachineName] = MachineName("inprocess")


def _require_positive_finite(value: float, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {result!r}.")
    return result


class _InMemoryEpochStore:
    """In-process epoch reader used when ``InProcessProjectPort`` has no ``runtime_root``."""

    __slots__ = ("_getter",)

    def __init__(self, getter: Callable[[], EpochFenceRecord | None]) -> None:
        self._getter = getter

    def read(self) -> EpochFenceRecord | None:
        return self._getter()


class InProcessProjectPort(ProjectPort):
    """Test-only in-process ``ProjectPort`` enforcing codec round-trips and ``Context()`` isolation."""

    def __init__(
        self,
        registry: FrozenHandlerRegistry,
        *,
        authority_guard: BindingAuthorityGuard | None = None,
        runtime_root: Path | None = None,
        runtime_id: RuntimeId | None = None,
        codec: SchemaCodec | None = None,
        machine_name: MachineName | None = None,
    ) -> None:
        if not isinstance(registry, FrozenHandlerRegistry):
            raise TypeError(f"registry must be FrozenHandlerRegistry, got {type(registry).__name__}")
        self._registry = registry
        self._authority_guard = authority_guard
        self._codec = _DEFAULT_CODEC if codec is None else codec
        self._runtime_id = _DEFAULT_RUNTIME_ID if runtime_id is None else runtime_id
        self._machine_name = _DEFAULT_MACHINE_NAME if machine_name is None else machine_name
        self._worker_pid = os.getpid()
        observed = observe_process_identity(self._worker_pid)
        self._worker_start_ticks = (
            observed.stat.start_time_ticks if observed.state == "present" and observed.stat else 0
        )
        self._file_epoch_store: EpochFenceStore | None = (
            None if runtime_root is None else EpochFenceStore(runtime_root, codec=self._codec)
        )
        self._epoch_store: Any = (
            _InMemoryEpochStore(self._in_memory_epoch_record)
            if self._file_epoch_store is None
            else self._file_epoch_store
        )
        self._current_epoch: Epoch | None = None
        self._highest_epoch: int = 0
        self._epoch_active: bool = False
        self._epoch_mode: EpochMode = "normal"
        self._buffered_events: deque[PortEvent[Any]] = deque()
        self._blocked_stop_bindings: set[BindingKey] = set()
        self._stop_epoch_budget_seconds: float | None = None
        self._stop_epoch_started_mono: float | None = None
        self._stop_epoch_deadline_mono: float | None = None
        self._stop_published_projects: set[ProjectId] = set()
        self._stop_failed_projects: set[ProjectId] = set()

    def _in_memory_epoch_record(self) -> EpochFenceRecord | None:
        if self._current_epoch is None:
            return None
        return EpochFenceRecord(
            protocol_version=PROTOCOL_VERSION,
            executor_epoch=self._current_epoch,
            active=self._epoch_active,
            mode=self._epoch_mode,
            updated_at="1970-01-01T00:00:00Z",
        )

    def _publish_epoch(self, epoch: Epoch, *, active: bool, mode: EpochMode) -> None:
        if self._file_epoch_store is not None:
            self._file_epoch_store.publish(epoch, active=active, mode=mode)
        self._current_epoch = epoch
        self._epoch_active = active
        self._epoch_mode = mode

    def _mint_next_epoch(self) -> Epoch:
        base = self._highest_epoch
        if self._file_epoch_store is not None:
            existing = self._file_epoch_store.read()
            if existing is not None and existing.executor_epoch.value > base:
                base = existing.executor_epoch.value
        next_epoch = Epoch(base + 1)
        self._highest_epoch = next_epoch.value
        return next_epoch

    @property
    def current_epoch(self) -> Epoch | None:
        return self._current_epoch

    def begin_epoch(self) -> Epoch:
        new_epoch = self._mint_next_epoch()
        self._publish_epoch(new_epoch, active=True, mode="normal")
        self._blocked_stop_bindings.clear()
        self._stop_epoch_budget_seconds = None
        self._stop_epoch_started_mono = None
        self._stop_epoch_deadline_mono = None
        self._stop_published_projects.clear()
        self._stop_failed_projects.clear()
        return new_epoch

    def fence_epoch(self) -> tuple[PortEvent[Any], ...]:
        if self._current_epoch is not None:
            self._publish_epoch(self._current_epoch, active=False, mode=self._epoch_mode)
        else:
            self._epoch_active = False
        return ()

    def submit(self, request: PortRequest[Any], *, gate_token: AdmitSend | None = None) -> SubmitReceipt:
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
        if contract.requires_send_gate:
            assert gate_token is not None
            gate_token.consume(
                request_id=request.request_id,
                tx_id=request.tx_id,
                executor_epoch=self._current_epoch,
            )

        req_limit = max_request_frame_bytes(contract)
        res_limit = max_response_frame_bytes(contract)
        deadline_remaining_ms = (
            None if request.deadline_mono is None else max(1, int((request.deadline_mono - now) * 1000.0))
        )
        wire_req = RequestEnvelope(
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
        req_type = RequestEnvelope[contract.request_payload_type]  # type: ignore[valid-type]
        encoded_req = self._codec.encode_bytes(req_type, wire_req, max_bytes=req_limit)
        decoded_req: RequestEnvelope[Any] = self._codec.decode_bytes(req_type, encoded_req, max_bytes=req_limit)

        event = self._dispatch_isolated(decoded_req, contract=contract, res_limit=res_limit, started_mono=now)
        if self._epoch_mode == "stop_epoch":
            if event.authority_status is AuthorityStatus.CURRENT and event.effect_status is EffectStatus.COMMITTED:
                self._stop_published_projects.add(request.binding_key.project_id)
            else:
                self._stop_failed_projects.add(request.binding_key.project_id)
        self._buffered_events.append(event)
        return SubmitReceipt(
            request_id=request.request_id,
            tx_id=request.tx_id,
            operation_kind=request.operation_kind,
            binding_key=request.binding_key,
            executor_epoch=self._current_epoch,
            worker_slot=0,
            accepted_at_mono=now,
        )

    def _dispatch_isolated(
        self,
        envelope: RequestEnvelope[Any],
        *,
        contract: OperationContract,
        res_limit: int,
        started_mono: float,
    ) -> PortEvent[Any]:
        try:
            actor = build_worker_actor(envelope, fallback_machine_name=self._machine_name)
        except ValidationError:
            return self._round_trip_event(
                envelope,
                contract=contract,
                res_limit=res_limit,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=IsolationReasonCode.CAPABILITY_DENIED.to_ref(),
                payload=None,
                started_mono=started_mono,
            )

        fence = WorkerMutationFence(self._epoch_store, envelope, authority_guard=self._authority_guard)
        try:
            fence.check_epoch_current()
        except ExecutorEpochFenced as exc:
            return self._round_trip_event(
                envelope,
                contract=contract,
                res_limit=res_limit,
                authority_status=AuthorityStatus.STALE_FENCED,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=exc.reason,
                payload=None,
                started_mono=started_mono,
            )

        ctx = contextvars.copy_context()
        outcome = dispatch_handler_fenced(
            self._registry.get(envelope.operation_kind),
            envelope,
            actor,
            fence,
            build_work_budget(envelope, contract),
            mutating=is_operation_mutating(contract, envelope.payload),
            invoke=ctx.run,
        )
        return self._round_trip_event(
            envelope,
            contract=contract,
            res_limit=res_limit,
            authority_status=outcome.authority_status,
            effect_status=outcome.effect_status,
            reason=outcome.reason,
            payload=outcome.payload,
            started_mono=started_mono,
        )

    def _round_trip_event(
        self,
        envelope: RequestEnvelope[Any],
        *,
        contract: OperationContract,
        res_limit: int,
        authority_status: AuthorityStatus,
        effect_status: EffectStatus,
        reason: ReasonRef | None,
        payload: Any,
        started_mono: float,
    ) -> PortEvent[Any]:
        res_type = ResponseEnvelope[contract.response_payload_type]  # type: ignore[valid-type]
        encoded_res, _ = encode_response_envelope(
            self._codec,
            envelope=envelope,
            contract=contract,
            worker_slot=0,
            worker_pid=self._worker_pid,
            worker_start_ticks=self._worker_start_ticks,
            authority_status=authority_status,
            effect_status=effect_status,
            reason=reason,
            payload=payload,
            retiring=False,
        )
        decoded_res: ResponseEnvelope[Any] = self._codec.decode_bytes(res_type, encoded_res, max_bytes=res_limit)
        return PortEvent(
            request_id=decoded_res.request_id,
            tx_id=decoded_res.tx_id,
            operation_kind=decoded_res.operation_kind,
            binding_key=decoded_res.binding_key,
            executor_epoch=decoded_res.executor_epoch,
            registry_revision=decoded_res.registry_revision,
            authority_status=decoded_res.authority_status,
            effect_status=decoded_res.effect_status,
            reason=decoded_res.reason,
            payload=decoded_res.payload,
            worker_slot=decoded_res.worker_slot,
            latency_ms=max(0.0, (time.monotonic() - started_mono) * 1000.0),
        )

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]:
        if type(max_events) is not int or max_events < 0:
            raise ValueError(f"max_events must be a non-negative strict int, got {max_events!r}")
        if max_events == 0 or not self._buffered_events:
            return ()
        return tuple(self._buffered_events.popleft() for _ in range(min(max_events, len(self._buffered_events))))

    def poll_interests(self) -> tuple[tuple[int, int], ...]:
        return ()

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        return frozenset()

    def has_unfinished_work(self) -> bool:
        return bool(self._buffered_events)

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
        slot_states = tuple(
            SlotDiagnostic(slot_index=idx, state=SlotState.FREE.value) for idx in range(WORKER_SLOT_CAPACITY)
        )
        return PoolHealthSnapshot(
            protocol_version=PROTOCOL_VERSION,
            executor_epoch=self._current_epoch,
            epoch_active=self._epoch_active,
            epoch_mode=self._epoch_mode,
            capacity=WORKER_SLOT_CAPACITY,
            supported_hang_limit=SUPPORTED_HANG_LIMIT,
            active_worker_count=0,
            idle_worker_count=0,
            overdue_worker_count=0,
            foreign_occupied_slot_count=0,
            unreaped_worker_count=0,
            buffered_event_count=len(self._buffered_events),
            free_slot_count=WORKER_SLOT_CAPACITY,
            envelope="healthy",
            oldest_overdue_mono=None,
            blocking_project_ids=(),
            slot_states=slot_states,
        )

    def drain_normal_epoch(self, *, grace_seconds: float = 0.5) -> tuple[PortEvent[Any], ...]:
        if self._current_epoch is not None:
            self._publish_epoch(self._current_epoch, active=False, mode="normal")
        else:
            self._epoch_active = False
        events = tuple(self._buffered_events)
        self._buffered_events.clear()
        return events

    def begin_stop_epoch(self, *, budget_seconds: float = 2.0) -> Epoch:
        budget = _require_positive_finite(budget_seconds, "budget_seconds")
        now = time.monotonic()
        new_epoch = self._mint_next_epoch()
        self._publish_epoch(new_epoch, active=True, mode="stop_epoch")
        self._stop_epoch_budget_seconds = budget
        self._stop_epoch_started_mono = now
        self._stop_epoch_deadline_mono = now + budget
        self._stop_published_projects.clear()
        self._stop_failed_projects.clear()
        return new_epoch

    def end_stop_epoch(self) -> StopEpochSummary:
        if self._current_epoch is None:
            raise RuntimeError("end_stop_epoch() called before begin_stop_epoch()")
        now = time.monotonic()
        stop_epoch = self._current_epoch
        budget = 2.0 if self._stop_epoch_budget_seconds is None else self._stop_epoch_budget_seconds
        started = now if self._stop_epoch_started_mono is None else self._stop_epoch_started_mono
        elapsed = max(0.0, now - started)
        self._publish_epoch(stop_epoch, active=False, mode="normal")
        self._stop_epoch_budget_seconds = None
        self._stop_epoch_started_mono = None
        self._stop_epoch_deadline_mono = None
        return StopEpochSummary(
            executor_epoch=stop_epoch,
            budget_seconds=budget,
            elapsed_seconds=elapsed,
            published_projects=tuple(sorted(self._stop_published_projects, key=lambda pid: pid.value)),
            failed_projects=tuple(
                sorted(self._stop_failed_projects - self._stop_published_projects, key=lambda pid: pid.value)
            ),
            skipped_blocked_projects=tuple(
                sorted({b.project_id for b in self._blocked_stop_bindings}, key=lambda pid: pid.value)
            ),
            timed_out=elapsed >= budget,
        )

    def close(self) -> PoolHealthSnapshot:
        if self._current_epoch is not None and self._epoch_active:
            self._publish_epoch(self._current_epoch, active=False, mode=self._epoch_mode)
        self._epoch_active = False
        return self.health_snapshot()


__all__ = ("InProcessProjectPort",)
