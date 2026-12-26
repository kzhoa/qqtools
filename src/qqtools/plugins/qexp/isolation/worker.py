"""Zero-business worker runtime shell, mutation fence, and exhaustive handler registry.

Enforces ``os.set_inheritable(slot_fd, False)`` on entry to ``serve_pool()``,
re-validates every request against ``OPERATION_CONTRACTS`` and attenuated
``VerifiedActor(principal=WORKER, delegator=...)``, preserves exact two-axis
``(AuthorityStatus, EffectStatus)`` semantics across pre-write / post-write /
post-commit fences, and verifies ``assert_lock_stack_empty()`` after every handler.
"""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Generic, Protocol, TypeVar

from ..kernel import (
    AuthorityStatus,
    BootId,
    EffectStatus,
    Epoch,
    HostId,
    Incarnation,
    MachineName,
    PrincipalKind,
    ProjectId,
    QexpError,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TxId,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from ..storage.errors import (
    InvalidFileTypeError,
    LockOrderViolationError,
    MutationFenceError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
)
from ..storage.locks import assert_lock_stack_empty
from ..storage.os_env import current_process_scope, observe_process_identity
from ..storage.store import MutationFence
from .codec import (
    FRAME_FLAG_RESPONSE,
    FRAME_FLAG_WORKER_RETIRING,
    MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
    CodecError,
    FrameProtocolError,
    FrameReader,
    FrameTruncatedError,
    FrameWriter,
    SchemaCodec,
)
from .contracts import (
    OPERATION_CONTRACTS,
    BindingKey,
    ContractViolationError,
    IsolationReasonCode,
    OperationContract,
    OperationKind,
    PortRequest,
    RequestEnvelope,
    ResponseEnvelope,
    validate_port_request,
)
from .sandbox import (
    SLOT_TAG_MAX_BYTES,
    WORKER_SLOT_CAPACITY,
    EpochFenceRecord,
    EpochFenceStore,
    SlotActiveRecord,
    SlotLockTable,
    decode_slot_tag,
    is_operation_mutating,
    max_request_frame_bytes,
    max_response_frame_bytes,
)

TReq = TypeVar("TReq")
TRes = TypeVar("TRes")

_RECV_CHUNK_BYTES: Final[int] = 65_536
_DEFAULT_WORKER_MACHINE_NAME: Final[MachineName] = MachineName("worker")


# ---------------------------------------------------------------------------
# Fencing Exceptions & Guard Protocol
# ---------------------------------------------------------------------------


class ExecutorEpochFenced(QexpError):
    """Raised when ``epoch.json`` is absent, corrupt, inactive, or does not match the request epoch."""

    def __init__(self, message: str, *, reason: ReasonRef | None = None) -> None:
        resolved = IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref() if reason is None else reason
        super().__init__(resolved.code, message, reason=resolved)


class BindingAuthorityFenced(QexpError):
    """Raised by an injected ``BindingAuthorityGuard`` when binding authority is stale."""

    def __init__(self, message: str, *, reason: ReasonRef | None = None) -> None:
        resolved = IsolationReasonCode.BINDING_AUTHORITY_FENCED.to_ref() if reason is None else reason
        super().__init__(resolved.code, message, reason=resolved)


class BindingAuthorityGuard(Protocol):
    """Injected by the worker entry point to re-verify local/shared binding authority before writes."""

    def verify_before_write(self, envelope: RequestEnvelope[Any]) -> None:
        """Raise ``BindingAuthorityFenced`` if the binding is no longer authorized to write."""
        ...


class WorkerMutationFence:
    """Per-request write fence tracking ``write_possible`` across epoch and binding checks."""

    __slots__ = ("_epoch_store", "_envelope", "_authority_guard", "_write_possible", "_require_agent_epoch")

    def __init__(
        self,
        epoch_store: EpochFenceStore,
        envelope: RequestEnvelope[Any],
        *,
        authority_guard: BindingAuthorityGuard | None = None,
        require_agent_epoch: bool = True,
    ) -> None:
        self._epoch_store = epoch_store
        self._envelope = envelope
        self._authority_guard = authority_guard
        self._write_possible = False
        self._require_agent_epoch = require_agent_epoch

    @property
    def write_possible(self) -> bool:
        """Return True once both epoch and authority checks have passed for at least one write."""
        return self._write_possible

    def check_epoch_current(self) -> EpochFenceRecord | None:
        """Verify ``epoch.json`` is active and matches ``envelope.executor_epoch`` (fail-closed)."""
        if not self._require_agent_epoch:
            return None
        try:
            record = self._epoch_store.read()
        except (
            CodecError,
            StrictJsonError,
            RecordSizeError,
            SymlinkRejectedError,
            InvalidFileTypeError,
            OSError,
        ) as exc:
            raise ExecutorEpochFenced(f"epoch.json unreadable or corrupt: {exc}") from exc
        if record is None:
            raise ExecutorEpochFenced("epoch.json is missing")
        if not record.active:
            raise ExecutorEpochFenced(f"executor epoch {record.executor_epoch.value} is inactive")
        if record.executor_epoch != self._envelope.executor_epoch:
            raise ExecutorEpochFenced(
                f"executor epoch mismatch: file={record.executor_epoch.value}, "
                f"request={self._envelope.executor_epoch.value}"
            )
        if record.mode == "stop_epoch":
            is_stop_snapshot = (
                self._envelope.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT
                and getattr(self._envelope.payload, "stop_snapshot", False) is True
            )
            if not is_stop_snapshot:
                raise ExecutorEpochFenced(f"stop_epoch forbids operation {self._envelope.operation_kind.value!r}")
        return record

    def is_epoch_still_current(self) -> bool:
        """Return True iff ``check_epoch_current()`` succeeds without raising."""
        try:
            self.check_epoch_current()
        except ExecutorEpochFenced:
            return False
        return True

    def before_write(self) -> None:
        """Verify epoch and binding authority before any shared write; mark ``write_possible`` only after both pass."""
        self.check_epoch_current()
        if self._authority_guard is not None:
            self._authority_guard.verify_before_write(self._envelope)
        self._write_possible = True

    def mutation_fence(self, shared_root: Path) -> MutationFence:
        """Return a ``storage.MutationFence`` bound to ``shared_root`` for ``fenced_mutations(...)``."""
        return MutationFence(root=shared_root, before_write=self.before_write)


# ---------------------------------------------------------------------------
# Handler Result, Protocol, and Exhaustive 12-Family Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HandlerResult(Generic[TRes]):
    """Outcome returned by a worker handler for one validated request."""

    effect_status: EffectStatus
    payload: TRes | None = None
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.effect_status) is not EffectStatus:
            raise ValidationError(
                "invalid_effect_status",
                f"HandlerResult.effect_status must be EffectStatus, got {type(self.effect_status).__name__}.",
            )
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError(
                "invalid_reason",
                f"HandlerResult.reason must be ReasonRef or None, got {type(self.reason).__name__}.",
            )


class WorkerHandler(Protocol[TReq, TRes]):
    """Callable contract implemented for each of the 12 ``OperationKind`` families."""

    def __call__(
        self,
        envelope: RequestEnvelope[TReq],
        actor: VerifiedActor,
        fence: WorkerMutationFence,
        budget: WorkBudget,
    ) -> HandlerResult[TRes]: ...


class FrozenHandlerRegistry:
    """Immutable handler map guaranteed to cover all 12 ``OperationKind`` families."""

    __slots__ = ("_handlers",)

    def __init__(self, handlers: Mapping[OperationKind, WorkerHandler[Any, Any]]) -> None:
        expected = set(OperationKind)
        actual = set(handlers.keys())
        if actual != expected:
            missing = sorted(kind.value for kind in expected - actual)
            extra = sorted(str(kind) for kind in actual - expected)
            raise ValueError(
                f"FrozenHandlerRegistry must cover all 12 OperationKinds (missing={missing!r}, extra={extra!r})"
            )
        self._handlers: Mapping[OperationKind, WorkerHandler[Any, Any]] = MappingProxyType(dict(handlers))

    def get(self, kind: OperationKind) -> WorkerHandler[Any, Any]:
        """Return registered handler for ``kind``."""
        return self._handlers[kind]

    def __len__(self) -> int:
        return len(self._handlers)

    def __contains__(self, kind: object) -> bool:
        return kind in self._handlers

    @property
    def handlers(self) -> Mapping[OperationKind, WorkerHandler[Any, Any]]:
        """Read-only mapping of all 12 registered handlers."""
        return self._handlers


class HandlerRegistry:
    """Mutable builder that enforces exhaustive registration of all 12 ``OperationKind``s on ``freeze()``."""

    def __init__(self) -> None:
        self._handlers: dict[OperationKind, WorkerHandler[Any, Any]] = {}

    def register(self, kind: OperationKind, handler: WorkerHandler[Any, Any]) -> None:
        """Register one handler for ``kind`` (rejects invalid kinds and duplicate registrations)."""
        if type(kind) is not OperationKind:
            raise TypeError(f"kind must be OperationKind, got {type(kind).__name__}")
        if not callable(handler):
            raise TypeError(f"handler for {kind.value!r} must be callable")
        if kind in self._handlers:
            raise ValueError(f"Duplicate handler registration for {kind.value!r}")
        self._handlers[kind] = handler

    def freeze(self) -> FrozenHandlerRegistry:
        """Freeze into an immutable registry; raise ``ValueError`` if any of the 12 families is missing."""
        expected_contracts = set(OPERATION_CONTRACTS.keys())
        expected_kinds = set(OperationKind)
        if expected_contracts != expected_kinds:
            raise ValueError("OPERATION_CONTRACTS does not match OperationKind")
        missing = sorted(kind.value for kind in expected_kinds - self._handlers.keys())
        if missing:
            raise ValueError(f"Missing handlers for OperationKind(s): {missing!r}")
        return FrozenHandlerRegistry(self._handlers)


# ---------------------------------------------------------------------------
# Generic Zero-Business WorkerRuntime
# ---------------------------------------------------------------------------


def _send_all_blocking(sock: socket.socket, frame_flags: int, payload: bytes, *, max_frame_bytes: int) -> None:
    writer = FrameWriter()
    writer.enqueue(frame_flags, payload, max_frame_bytes=max_frame_bytes)
    while writer.has_pending_bytes:
        writer.flush(sock)


def unwrap_fence_error(exc: BaseException) -> ExecutorEpochFenced | BindingAuthorityFenced | None:
    if isinstance(exc, (ExecutorEpochFenced, BindingAuthorityFenced)):
        return exc
    if isinstance(exc, MutationFenceError):
        cause = exc.__cause__
        if isinstance(cause, (ExecutorEpochFenced, BindingAuthorityFenced)):
            return cause
    return None


def _extract_echo_identity(
    raw_obj: Mapping[str, Any],
    *,
    worker_slot: int | None,
    worker_pid: int,
    worker_start_ticks: int,
) -> dict[str, Any] | None:
    """Safely extract identity fields from an invalid request dict so worker can return a typed reject frame."""
    try:
        op_raw = raw_obj.get("operation_kind")
        if type(op_raw) is not str:
            return None
        op_kind = OperationKind(op_raw)
        raw_bk = raw_obj.get("binding_key")
        if type(raw_bk) is not dict:
            return None
        proto = raw_obj.get("protocol_version")
        epoch = raw_obj.get("executor_epoch")
        reg_rev = raw_obj.get("registry_revision")
        if type(proto) is not int or type(epoch) is not int or type(reg_rev) is not int:
            return None
        binding_key = BindingKey(
            runtime_id=RuntimeId(raw_bk["runtime_id"]),
            project_id=ProjectId(raw_bk["project_id"]),
            binding_gen=Incarnation(raw_bk["binding_gen"]),
        )
        return {
            "protocol_version": PROTOCOL_VERSION,
            "runtime_id": RuntimeId(raw_obj["runtime_id"]),
            "executor_epoch": Epoch(epoch),
            "request_id": RequestId(raw_obj["request_id"]),
            "tx_id": TxId(raw_obj["tx_id"]),
            "operation_kind": op_kind,
            "binding_key": binding_key,
            "registry_revision": Revision(reg_rev),
            "worker_slot": worker_slot,
            "worker_pid": worker_pid,
            "worker_start_ticks": worker_start_ticks,
        }
    except (KeyError, TypeError, ValueError, ValidationError):
        return None


def build_worker_actor(envelope: RequestEnvelope[Any], *, fallback_machine_name: MachineName) -> VerifiedActor:
    payload_machine = getattr(envelope.payload, "machine_name", None)
    machine_name = payload_machine if type(payload_machine) is MachineName else fallback_machine_name
    attenuated_caps = effective_capabilities(PrincipalKind.WORKER, delegator=envelope.delegator_principal)
    return VerifiedActor.for_principal(
        PrincipalKind.WORKER,
        machine_name=machine_name,
        delegator=envelope.delegator_principal,
        capabilities=attenuated_caps,
        runtime_id=envelope.runtime_id,
        executor_epoch=envelope.executor_epoch,
        registration_generation=envelope.binding_key.binding_gen,
    )


def build_work_budget(envelope: RequestEnvelope[Any], contract: OperationContract) -> WorkBudget:
    soft_deadline_ms = max(1, int(contract.soft_budget_seconds * 1000))
    if envelope.deadline_mono is not None:
        soft_deadline_ms = max(1, min(soft_deadline_ms, int((envelope.deadline_mono - time.monotonic()) * 1000)))
    return WorkBudget(
        WorkBudgetPolicy(
            items_limit=contract.budget_items_limit,
            operations_limit=contract.budget_operations_limit,
            bytes_limit=contract.budget_bytes_limit,
            soft_deadline_ms=soft_deadline_ms,
        ),
        clock_ns=time.monotonic_ns,
    )


@dataclass(frozen=True, slots=True)
class FencedDispatchOutcome:
    """Classified ``(AuthorityStatus, EffectStatus)`` outcome from fenced handler execution."""

    authority_status: AuthorityStatus
    effect_status: EffectStatus
    reason: ReasonRef | None
    payload: Any
    retiring: bool


def dispatch_handler_fenced(
    handler: WorkerHandler,
    envelope: RequestEnvelope[Any],
    actor: VerifiedActor,
    fence: WorkerMutationFence,
    budget: WorkBudget,
    *,
    mutating: bool,
    retire_always: bool = False,
    invoke: Callable[..., Any] | None = None,
) -> FencedDispatchOutcome:
    """Execute ``handler`` with unified authority, effect, fence, and lock-leak classification."""
    if envelope.deadline_mono is not None and time.monotonic() >= envelope.deadline_mono:
        return FencedDispatchOutcome(
            AuthorityStatus.CURRENT,
            EffectStatus.PROVEN_NO_EFFECT,
            IsolationReasonCode.REQUEST_EXPIRED.to_ref(),
            None,
            retire_always,
        )
    retiring = retire_always
    authority_status = AuthorityStatus.CURRENT
    effect_status = EffectStatus.UNKNOWN if mutating else EffectStatus.PROVEN_NO_EFFECT
    payload: Any = None
    reason: ReasonRef | None = None

    try:
        result = (
            handler(envelope, actor, fence, budget)
            if invoke is None
            else invoke(handler, envelope, actor, fence, budget)
        )
    except BaseException as exc:
        lock_leaked = False
        try:
            assert_lock_stack_empty()
        except LockOrderViolationError:
            lock_leaked = True
        retiring = True
        fence_err = unwrap_fence_error(exc)
        if fence_err is not None:
            authority_status = AuthorityStatus.STALE_FENCED
            effect_status = EffectStatus.UNKNOWN if fence.write_possible else EffectStatus.PROVEN_NO_EFFECT
            reason = fence_err.reason
        elif isinstance(exc, Exception):
            authority_status = (
                AuthorityStatus.CURRENT if fence.is_epoch_still_current() else AuthorityStatus.STALE_FENCED
            )
            effect_status = (
                EffectStatus.UNKNOWN if (fence.write_possible or mutating) else EffectStatus.PROVEN_NO_EFFECT
            )
            if isinstance(exc, QexpError) and exc.reason is not None:
                reason = exc.reason
            else:
                reason = IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref()
        else:
            raise
        if lock_leaked and fence.write_possible:
            effect_status = EffectStatus.UNKNOWN
    else:
        lock_leaked = False
        try:
            assert_lock_stack_empty()
        except LockOrderViolationError:
            lock_leaked = True
            retiring = True

        if not isinstance(result, HandlerResult):
            retiring = True
            authority_status = (
                AuthorityStatus.CURRENT if fence.is_epoch_still_current() else AuthorityStatus.STALE_FENCED
            )
            effect_status = (
                EffectStatus.UNKNOWN if (fence.write_possible or mutating) else EffectStatus.PROVEN_NO_EFFECT
            )
            reason = IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref()
            payload = None
        else:
            epoch_current = fence.is_epoch_still_current()
            if not epoch_current:
                retiring = True
                authority_status = AuthorityStatus.STALE_FENCED
                if result.effect_status is EffectStatus.COMMITTED:
                    # Winning write occurred before epoch flip: preserve receipt and payload.
                    effect_status = EffectStatus.COMMITTED
                    payload = result.payload
                    reason = result.reason or IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
                elif result.effect_status is EffectStatus.PROVEN_NO_EFFECT and not fence.write_possible:
                    effect_status = EffectStatus.PROVEN_NO_EFFECT
                    payload = result.payload
                    reason = result.reason or IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
                else:
                    effect_status = EffectStatus.UNKNOWN
                    payload = None
                    reason = result.reason or IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
            else:
                authority_status = AuthorityStatus.CURRENT
                effect_status = result.effect_status
                payload = result.payload
                reason = result.reason
                if lock_leaked and effect_status is not EffectStatus.COMMITTED:
                    effect_status = (
                        EffectStatus.UNKNOWN if (fence.write_possible or mutating) else EffectStatus.PROVEN_NO_EFFECT
                    )
            if effect_status is EffectStatus.UNKNOWN:
                retiring = True

    return FencedDispatchOutcome(
        authority_status=authority_status,
        effect_status=effect_status,
        reason=reason,
        payload=payload,
        retiring=retiring,
    )


def encode_response_envelope(
    codec: SchemaCodec,
    *,
    envelope: RequestEnvelope[Any],
    contract: OperationContract,
    worker_slot: int | None,
    worker_pid: int,
    worker_start_ticks: int,
    authority_status: AuthorityStatus,
    effect_status: EffectStatus,
    reason: ReasonRef | None,
    payload: Any,
    retiring: bool,
) -> tuple[bytes, bool]:
    """Encode a ``ResponseEnvelope`` with fail-closed ``CODEC_RESPONSE_REJECTED`` fallback."""
    res_type = ResponseEnvelope[contract.response_payload_type]  # type: ignore[valid-type]
    res_limit = max_response_frame_bytes(contract)
    response = ResponseEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=envelope.runtime_id,
        executor_epoch=envelope.executor_epoch,
        request_id=envelope.request_id,
        tx_id=envelope.tx_id,
        operation_kind=envelope.operation_kind,
        binding_key=envelope.binding_key,
        registry_revision=envelope.registry_revision,
        worker_slot=worker_slot,
        worker_pid=worker_pid,
        worker_start_ticks=worker_start_ticks,
        authority_status=authority_status,
        effect_status=effect_status,
        reason=reason,
        worker_retiring=retiring,
        payload=payload,
    )
    try:
        if payload is not None:
            codec.encode_bytes(
                contract.response_payload_type,
                payload,
                max_bytes=contract.max_response_bytes,
            )
        encoded = codec.encode_bytes(res_type, response, max_bytes=res_limit)
        return encoded, retiring
    except CodecError:
        fallback_effect = effect_status if effect_status is EffectStatus.PROVEN_NO_EFFECT else EffectStatus.UNKNOWN
        fallback = ResponseEnvelope(
            protocol_version=PROTOCOL_VERSION,
            runtime_id=envelope.runtime_id,
            executor_epoch=envelope.executor_epoch,
            request_id=envelope.request_id,
            tx_id=envelope.tx_id,
            operation_kind=envelope.operation_kind,
            binding_key=envelope.binding_key,
            registry_revision=envelope.registry_revision,
            worker_slot=worker_slot,
            worker_pid=worker_pid,
            worker_start_ticks=worker_start_ticks,
            authority_status=authority_status,
            effect_status=fallback_effect,
            reason=IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref(),
            worker_retiring=True,
            payload=None,
        )
        encoded = codec.encode_bytes(res_type, fallback, max_bytes=res_limit)
        return encoded, True


class WorkerRuntime:
    """Zero-business worker main-loop shell supporting pool reuse and oneshot execution."""

    def __init__(
        self,
        runtime_root: Path,
        registry: FrozenHandlerRegistry,
        *,
        authority_guard: BindingAuthorityGuard | None = None,
        codec: SchemaCodec | None = None,
        machine_name: MachineName | None = None,
    ) -> None:
        if not isinstance(registry, FrozenHandlerRegistry):
            raise TypeError(f"registry must be FrozenHandlerRegistry, got {type(registry).__name__}")
        self._runtime_root = Path(runtime_root)
        self._epoch_store = EpochFenceStore(self._runtime_root, codec=codec)
        self._registry = registry
        self._authority_guard = authority_guard
        self._codec = SchemaCodec() if codec is None else codec
        self._machine_name = _DEFAULT_WORKER_MACHINE_NAME if machine_name is None else machine_name

        self._worker_pid = os.getpid()
        self._process_scope = current_process_scope()
        observed = observe_process_identity(self._worker_pid)
        if observed.state != "present" or observed.stat is None:
            raise RuntimeError(f"Unable to observe own /proc/{self._worker_pid}/stat (state={observed.state!r})")
        self._worker_start_ticks = observed.stat.start_time_ticks

    def _update_slot_owner_tag(
        self,
        slot_fd: int,
        *,
        slot_index: int,
        executor_epoch: Epoch,
        binding_key: BindingKey | None,
        request_id: RequestId | None,
        tx_id: TxId | None,
    ) -> bool:
        try:
            prev_raw = os.pread(slot_fd, SLOT_TAG_MAX_BYTES, 0)
            prev_tag = decode_slot_tag(prev_raw, codec=self._codec)
            owner_instance_id = None if prev_tag is None else prev_tag.owner_instance_id
            record = SlotActiveRecord(
                protocol_version=PROTOCOL_VERSION,
                phase="active" if binding_key is not None else "idle",
                slot_index=slot_index,
                executor_epoch=executor_epoch,
                host_id=HostId(self._process_scope.host_id),
                boot_id=BootId(self._process_scope.boot_id),
                pid_ns=self._process_scope.pid_ns_inode,
                pid=self._worker_pid,
                start_ticks=self._worker_start_ticks,
                owner_instance_id=owner_instance_id,
                binding_key=binding_key,
                request_id=request_id,
                tx_id=tx_id,
            )
            SlotLockTable(
                self._runtime_root,
                capacity=max(WORKER_SLOT_CAPACITY, slot_index + 1),
                codec=self._codec,
            ).write_slot_active(record)
        except (OSError, CodecError, ValidationError):
            return False
        return True

    def serve_pool(self, channel: socket.socket, *, slot_fd: int, slot_index: int) -> int:
        """Serve sequential ``QXP2`` requests until retirement or clean EOF; never leak ``slot_fd``."""
        os.set_inheritable(slot_fd, False)
        if type(slot_index) is not int or slot_index < 0:
            raise ValueError(f"slot_index must be a non-negative int, got {slot_index!r}")
        channel.setblocking(True)
        try:
            return self._serve_loop(channel, worker_slot=slot_index, slot_fd=slot_fd, retire_always=False)
        finally:
            try:
                channel.close()
            except OSError:
                pass
            try:
                os.close(slot_fd)
            except OSError:
                pass

    def serve_oneshot(self, channel: socket.socket) -> int:
        """Serve exactly one ``QXP2`` request and exit cleanly with ``FRAME_FLAG_WORKER_RETIRING``."""
        channel.setblocking(True)
        try:
            return self._serve_loop(channel, worker_slot=None, slot_fd=None, retire_always=True)
        finally:
            try:
                channel.close()
            except OSError:
                pass

    def _serve_loop(
        self,
        channel: socket.socket,
        *,
        worker_slot: int | None,
        slot_fd: int | None,
        retire_always: bool,
    ) -> int:
        reader = FrameReader(max_frame_bytes=MAX_FRAME_BYTES)
        while True:
            frame_result = self._read_single_request_frame(channel, reader)
            if frame_result == "eof":
                return 0
            if frame_result == "error":
                return 1
            frame_flags, raw_payload = frame_result
            if (frame_flags & FRAME_FLAG_RESPONSE) != 0:
                return 1
            retiring, exit_code = self._process_request(
                channel,
                raw_payload=raw_payload,
                worker_slot=worker_slot,
                slot_fd=slot_fd,
                retire_always=retire_always,
            )
            if retiring:
                return exit_code

    def _read_single_request_frame(
        self,
        channel: socket.socket,
        reader: FrameReader,
    ) -> tuple[int, bytes] | str:
        while True:
            try:
                chunk = channel.recv(_RECV_CHUNK_BYTES)
            except OSError:
                return "error"
            if chunk == b"":
                try:
                    reader.on_eof()
                except FrameTruncatedError:
                    return "error"
                return "eof"
            try:
                frames = reader.feed(chunk)
            except FrameProtocolError:
                return "error"
            if frames:
                if len(frames) != 1 or reader.has_buffered_bytes:
                    return "error"
                return frames[0]

    def _process_request(
        self,
        channel: socket.socket,
        *,
        raw_payload: bytes,
        worker_slot: int | None,
        slot_fd: int | None,
        retire_always: bool,
    ) -> tuple[bool, int]:
        try:
            raw_obj = self._codec.strict_json.decode_bytes(
                raw_payload,
                max_bytes=MAX_FRAME_BYTES,
                record_type="RequestEnvelope",
            )
        except (RecordSizeError, StrictJsonError):
            return True, 1

        if type(raw_obj) is not dict:
            return True, 1

        op_raw = raw_obj.get("operation_kind")
        try:
            op_kind = OperationKind(op_raw) if type(op_raw) is str else None
        except ValueError:
            op_kind = None

        if op_kind is None:
            return self._send_echo_rejection(channel, raw_obj, worker_slot=worker_slot)

        contract = OPERATION_CONTRACTS[op_kind]
        req_limit = max_request_frame_bytes(contract)
        res_limit = max_response_frame_bytes(contract)
        req_type = RequestEnvelope[contract.request_payload_type]  # type: ignore[valid-type]

        try:
            envelope: RequestEnvelope[Any] = self._codec.decode_bytes(req_type, raw_payload, max_bytes=req_limit)
        except CodecError:
            return self._send_echo_rejection(channel, raw_obj, worker_slot=worker_slot, max_frame_bytes=res_limit)

        if envelope.protocol_version != PROTOCOL_VERSION:
            self._send_response(
                channel,
                envelope=envelope,
                contract=contract,
                worker_slot=worker_slot,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
                payload=None,
                retiring=True,
            )
            return True, 0

        try:
            actor = build_worker_actor(envelope, fallback_machine_name=self._machine_name)
        except ValidationError:
            self._send_response(
                channel,
                envelope=envelope,
                contract=contract,
                worker_slot=worker_slot,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=IsolationReasonCode.CAPABILITY_DENIED.to_ref(),
                payload=None,
                retiring=True,
            )
            return True, 0

        port_request = PortRequest(
            request_id=envelope.request_id,
            tx_id=envelope.tx_id,
            operation_kind=envelope.operation_kind,
            binding_key=envelope.binding_key,
            canonical_shared_root=envelope.canonical_shared_root,
            registry_revision=envelope.registry_revision,
            delegator_principal=envelope.delegator_principal,
            actor_capabilities=actor.capabilities,
            binding_enabled=envelope.binding_enabled,
            source_revisions=envelope.source_revisions,
            payload=envelope.payload,
        )
        try:
            validate_port_request(port_request, contract=contract, codec=self._codec)
        except ContractViolationError as exc:
            self._send_response(
                channel,
                envelope=envelope,
                contract=contract,
                worker_slot=worker_slot,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=exc.reason,
                payload=None,
                retiring=True,
            )
            return True, 0

        # Atomically publish active-request metadata BEFORE any epoch read or handler I/O (never truncating slot_fd).
        if slot_fd is not None and worker_slot is not None:
            if not self._update_slot_owner_tag(
                slot_fd,
                slot_index=worker_slot,
                executor_epoch=envelope.executor_epoch,
                binding_key=envelope.binding_key,
                request_id=envelope.request_id,
                tx_id=envelope.tx_id,
            ):
                self._send_response(
                    channel,
                    envelope=envelope,
                    contract=contract,
                    worker_slot=worker_slot,
                    authority_status=AuthorityStatus.CURRENT,
                    effect_status=EffectStatus.PROVEN_NO_EFFECT,
                    reason=IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref(),
                    payload=None,
                    retiring=True,
                )
                return True, 1

        require_agent_epoch = not (
            retire_always
            and worker_slot is None
            and envelope.delegator_principal in (PrincipalKind.CLI, PrincipalKind.CLI_DRAIN)
        )
        fence = WorkerMutationFence(
            self._epoch_store,
            envelope,
            authority_guard=self._authority_guard,
            require_agent_epoch=require_agent_epoch,
        )
        try:
            fence.check_epoch_current()
        except ExecutorEpochFenced as exc:
            self._send_response(
                channel,
                envelope=envelope,
                contract=contract,
                worker_slot=worker_slot,
                authority_status=AuthorityStatus.STALE_FENCED,
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reason=exc.reason,
                payload=None,
                retiring=True,
            )
            return True, 0

        handler = self._registry.get(op_kind)
        budget = build_work_budget(envelope, contract)
        mutating = is_operation_mutating(contract, envelope.payload)

        outcome = dispatch_handler_fenced(
            handler,
            envelope,
            actor,
            fence,
            budget,
            mutating=mutating,
            retire_always=retire_always,
        )

        self._send_response(
            channel,
            envelope=envelope,
            contract=contract,
            worker_slot=worker_slot,
            authority_status=outcome.authority_status,
            effect_status=outcome.effect_status,
            reason=outcome.reason,
            payload=outcome.payload,
            retiring=outcome.retiring,
        )
        if not outcome.retiring and slot_fd is not None and worker_slot is not None:
            if not self._update_slot_owner_tag(
                slot_fd,
                slot_index=worker_slot,
                executor_epoch=envelope.executor_epoch,
                binding_key=None,
                request_id=envelope.request_id,
                tx_id=envelope.tx_id,
            ):
                return True, 1
        return outcome.retiring, 0

    def _send_echo_rejection(
        self,
        channel: socket.socket,
        raw_obj: Mapping[str, Any],
        *,
        worker_slot: int | None,
        max_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> tuple[bool, int]:
        identity = _extract_echo_identity(
            raw_obj,
            worker_slot=worker_slot,
            worker_pid=self._worker_pid,
            worker_start_ticks=self._worker_start_ticks,
        )
        if identity is None:
            return True, 1
        op_kind: OperationKind = identity["operation_kind"]
        contract = OPERATION_CONTRACTS[op_kind]
        res_type = ResponseEnvelope[contract.response_payload_type]  # type: ignore[valid-type]
        response = ResponseEnvelope(
            **identity,
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
            worker_retiring=True,
            payload=None,
        )
        res_limit = min(max_frame_bytes, max_response_frame_bytes(contract))
        try:
            encoded = self._codec.encode_bytes(res_type, response, max_bytes=res_limit)
            _send_all_blocking(
                channel,
                FRAME_FLAG_RESPONSE | FRAME_FLAG_WORKER_RETIRING,
                encoded,
                max_frame_bytes=res_limit,
            )
        except (CodecError, FrameProtocolError, OSError):
            return True, 1
        return True, 0

    def _send_response(
        self,
        channel: socket.socket,
        *,
        envelope: RequestEnvelope[Any],
        contract: OperationContract,
        worker_slot: int | None,
        authority_status: AuthorityStatus,
        effect_status: EffectStatus,
        reason: ReasonRef | None,
        payload: Any,
        retiring: bool,
    ) -> None:
        res_limit = max_response_frame_bytes(contract)
        encoded, retiring = encode_response_envelope(
            self._codec,
            envelope=envelope,
            contract=contract,
            worker_slot=worker_slot,
            worker_pid=self._worker_pid,
            worker_start_ticks=self._worker_start_ticks,
            authority_status=authority_status,
            effect_status=effect_status,
            reason=reason,
            payload=payload,
            retiring=retiring,
        )

        flags = FRAME_FLAG_RESPONSE | (FRAME_FLAG_WORKER_RETIRING if retiring else 0)
        try:
            _send_all_blocking(channel, flags, encoded, max_frame_bytes=res_limit)
        except OSError:
            return


__all__ = (
    "BindingAuthorityFenced",
    "BindingAuthorityGuard",
    "ExecutorEpochFenced",
    "FrozenHandlerRegistry",
    "HandlerRegistry",
    "HandlerResult",
    "WorkerHandler",
    "WorkerMutationFence",
    "WorkerRuntime",
)
