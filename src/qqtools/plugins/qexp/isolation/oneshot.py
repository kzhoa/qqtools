"""Independent 1-slot ``OneShotIsolatedPort``.

Shares the exact ``validate_port_request()`` contract validator, ``AdmitSend``
single-use send-gate rules, and strict ``SchemaCodec`` serialization used by
``PooledWorkerPort`` (zero ``fcntl``, ``json``, ``hashlib``, ``threading``, or ``asyncio``).
"""

from __future__ import annotations

import atexit
import errno
import math
import os
import selectors
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, TypeVar

from .._pkg import PACKAGE_ROOT
from ..kernel import AuthorityStatus, EffectStatus, Epoch, PrincipalKind, ReasonRef, RuntimeId
from ..storage.codec import StrictJsonCodec
from ..storage.errors import RecordSizeError, StrictJsonError
from ..storage.os_env import ProcessScope, current_process_scope, observe_process_identity, signal_exact_process
from .codec import (
    FRAME_FLAG_RESPONSE,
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
    ContractViolationError,
    IsolationReasonCode,
    PortEvent,
    PortRequest,
    RequestEnvelope,
    ResponseEnvelope,
    validate_port_request,
)
from .sandbox import (
    EpochFenceStore,
    IdentityMismatchError,
    _verify_raw_response_identity,
    is_operation_mutating,
    max_request_frame_bytes,
    max_response_frame_bytes,
    verify_response_identity,
)
from .send_gate import AdmitSend

TReq = TypeVar("TReq")

OneShotCommandBuilder = Callable[[Path, int], Sequence[str]]

_DEFAULT_CODEC: Final[SchemaCodec] = SchemaCodec()
_RECV_CHUNK_BYTES: Final[int] = 65_536
_ONESHOT_REAP_TIMEOUT_SECONDS: Final[float] = 0.15
_ONESHOT_TIMEOUT_REAP_BUDGET_SECONDS: Final[float] = 0.05
_POLL_SLEEP_SLICE_SECONDS: Final[float] = 0.005
_DeferredEntry = tuple[object, subprocess.Popen[bytes], ProcessScope | None, int | None]
_DEFERRED_UNREAPED_CHILDREN: deque[_DeferredEntry] = deque()
_READONLY_HELPER_OWNER_TOKEN: Final[object] = object()


def _record_deferred_unreaped(
    owner_token: object,
    proc: subprocess.Popen[bytes],
    scope: ProcessScope | None,
    start_ticks: int | None,
) -> None:
    if proc.returncode is not None:
        return
    for _tok, existing, _s, _t in list(_DEFERRED_UNREAPED_CHILDREN):
        if existing is proc:
            return
    _DEFERRED_UNREAPED_CHILDREN.append((owner_token, proc, scope, start_ticks))


def _reap_deferred_entries(
    *,
    budget_seconds: float = _ONESHOT_TIMEOUT_REAP_BUDGET_SECONDS,
    owner_token: object | None = None,
) -> int:
    """Atomically claim matching deferred entries via ``deque.popleft`` and merge back any still unreaped."""
    claimed: list[_DeferredEntry] = []
    scan_limit = len(_DEFERRED_UNREAPED_CHILDREN)
    for _ in range(scan_limit):
        try:
            entry = _DEFERRED_UNREAPED_CHILDREN.popleft()
        except IndexError:
            break
        if owner_token is not None and entry[0] is not owner_token:
            _DEFERRED_UNREAPED_CHILDREN.append(entry)
            continue
        claimed.append(entry)
    if not claimed:
        return 0
    reaped_count = 0
    deadline = time.monotonic() + max(0.0, budget_seconds)
    for idx, entry in enumerate(claimed):
        _tok, proc, scope, start_ticks = entry
        if proc.returncode is not None:
            continue
        remaining = max(0.0, deadline - time.monotonic())
        try:
            reaped = _bounded_kill_and_reap(proc, scope=scope, start_ticks=start_ticks, budget_seconds=remaining)
        except BaseException:
            _DEFERRED_UNREAPED_CHILDREN.append(entry)
            for tail in claimed[idx + 1 :]:
                _DEFERRED_UNREAPED_CHILDREN.append(tail)
            raise
        if reaped:
            reaped_count += 1
        else:
            _DEFERRED_UNREAPED_CHILDREN.append(entry)
    return reaped_count


atexit.register(_reap_deferred_entries, budget_seconds=_ONESHOT_REAP_TIMEOUT_SECONDS)


def _require_positive_finite(value: float, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {result!r}.")
    return result


def _safe_close_socket(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _bounded_kill_and_reap(
    proc: subprocess.Popen[bytes] | None,
    *,
    scope: ProcessScope | None,
    start_ticks: int | None,
    budget_seconds: float = _ONESHOT_REAP_TIMEOUT_SECONDS,
) -> bool:
    if proc is None:
        return True
    if proc.poll() is None:
        if scope is not None and start_ticks is not None:
            signal_exact_process(
                proc.pid,
                start_ticks,
                signal.SIGKILL,
                expected_boot_id=scope.boot_id,
                expected_pid_ns_inode=scope.pid_ns_inode,
                expected_host_id=scope.host_id,
            )
        else:
            try:
                proc.kill()
            except OSError:
                pass
    deadline = time.monotonic() + max(0.0, budget_seconds)
    while proc.poll() is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(_POLL_SLEEP_SLICE_SECONDS, remaining))
    return proc.poll() is not None


class OneShotIsolatedPort:
    """Independent 1-slot short-lived isolated worker for ``--timeout`` CLI paths.

    Never acquires or touches Agent's 4 ``worker-slot-{0..3}.lock`` files.
    """

    def __init__(
        self,
        runtime_root: Path,
        *,
        runtime_id: RuntimeId,
        worker_module: str | None = None,
        worker_command_builder: OneShotCommandBuilder | None = None,
        codec: SchemaCodec | None = None,
        worker_env: Mapping[str, str] | None = None,
    ) -> None:
        if type(runtime_id) is not RuntimeId:
            raise TypeError(f"runtime_id must be RuntimeId, got {type(runtime_id).__name__}")
        resolved_module = f"{PACKAGE_ROOT}.entry.worker" if worker_module is None else worker_module
        if (
            type(resolved_module) is not str
            or not resolved_module
            or "\x00" in resolved_module
            or any(ch.isspace() for ch in resolved_module)
        ):
            raise ValueError(f"Invalid worker_module: {resolved_module!r}")

        self._runtime_root = Path(runtime_root)
        self._runtime_id = runtime_id
        self._worker_module = resolved_module
        self._command_builder: OneShotCommandBuilder = (
            self._default_command_builder if worker_command_builder is None else worker_command_builder
        )
        self._codec = _DEFAULT_CODEC if codec is None else codec
        self._worker_env = None if worker_env is None else dict(worker_env)
        self._epoch_store = EpochFenceStore(self._runtime_root, codec=self._codec)
        self._owner_token = object()

    @property
    def unreaped_children(self) -> tuple[tuple[int, int | None], ...]:
        """Return ``(pid, start_ticks)`` pairs for timed-out children not yet confirmed reaped."""
        return tuple(
            (proc.pid, ticks)
            for tok, proc, _scope, ticks in list(_DEFERRED_UNREAPED_CHILDREN)
            if tok is self._owner_token and proc.returncode is None
        )

    @classmethod
    def deferred_unreaped_children(cls) -> tuple[tuple[int, int | None], ...]:
        """Return process-wide ``(pid, start_ticks)`` pairs awaiting deferred reaping across all ports."""
        return tuple(
            (proc.pid, ticks)
            for _tok, proc, _scope, ticks in list(_DEFERRED_UNREAPED_CHILDREN)
            if proc.returncode is None
        )

    @classmethod
    def reap_all_pending(cls, *, budget_seconds: float = _ONESHOT_TIMEOUT_REAP_BUDGET_SECONDS) -> int:
        """Attempt bounded deferred kill/reap across all process-wide temporary one-shot ports."""
        return _reap_deferred_entries(budget_seconds=budget_seconds)

    def reap_pending(self, *, budget_seconds: float = _ONESHOT_TIMEOUT_REAP_BUDGET_SECONDS) -> int:
        """Attempt bounded deferred kill/reap of any previously unreaped short-lived children."""
        deadline = time.monotonic() + max(0.0, budget_seconds)
        reaped_own = _reap_deferred_entries(
            budget_seconds=max(0.0, deadline - time.monotonic()),
            owner_token=self._owner_token,
        )
        reaped_other = _reap_deferred_entries(budget_seconds=max(0.0, deadline - time.monotonic()))
        return reaped_own + reaped_other

    @property
    def worker_module(self) -> str:
        """Module path passed to ``python -m`` when no custom command builder is given."""
        return self._worker_module

    def _default_command_builder(self, runtime_root: Path, channel_fd: int) -> tuple[str, ...]:
        return (
            sys.executable,
            "-m",
            self._worker_module,
            "--runtime-root",
            str(runtime_root),
            "--mode",
            "oneshot",
            "--channel-fd",
            str(channel_fd),
        )

    def _failure_event(
        self,
        request: PortRequest[Any],
        *,
        executor_epoch: Epoch,
        mutating: bool,
        authority_status: AuthorityStatus,
        reason: ReasonRef,
        started_mono: float,
    ) -> PortEvent[Any]:
        latency_ms = max(0.0, (time.monotonic() - started_mono) * 1000.0)
        return PortEvent(
            request_id=request.request_id,
            tx_id=request.tx_id,
            operation_kind=request.operation_kind,
            binding_key=request.binding_key,
            executor_epoch=executor_epoch,
            registry_revision=request.registry_revision,
            authority_status=authority_status,
            effect_status=EffectStatus.UNKNOWN if mutating else EffectStatus.PROVEN_NO_EFFECT,
            reason=reason,
            payload=None,
            worker_slot=None,
            latency_ms=latency_ms,
        )

    def execute(
        self,
        request: PortRequest[TReq],
        *,
        timeout_seconds: float,
        gate_token: AdmitSend | None = None,
    ) -> PortEvent[Any]:
        """Execute one request in a dedicated short-lived child bounded strictly by ``timeout_seconds``."""
        timeout = _require_positive_finite(timeout_seconds, "timeout_seconds")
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

        self.reap_pending(budget_seconds=0.0)
        if request.delegator_principal in (PrincipalKind.CLI, PrincipalKind.CLI_DRAIN):
            executor_epoch = Epoch(1)
        else:
            epoch_record = self._epoch_store.read()
            executor_epoch = Epoch(1) if epoch_record is None else epoch_record.executor_epoch

        if contract.requires_send_gate:
            assert gate_token is not None
            gate_token.consume(
                request_id=request.request_id,
                tx_id=request.tx_id,
                executor_epoch=executor_epoch,
            )

        started_mono = time.monotonic()
        deadline = started_mono + timeout
        if request.deadline_mono is not None:
            deadline = min(deadline, request.deadline_mono)
        mutating = is_operation_mutating(contract, request.payload)
        req_limit = max_request_frame_bytes(contract)
        res_limit = max_response_frame_bytes(contract)

        envelope = RequestEnvelope(
            protocol_version=PROTOCOL_VERSION,
            runtime_id=self._runtime_id,
            executor_epoch=executor_epoch,
            request_id=request.request_id,
            tx_id=request.tx_id,
            operation_kind=request.operation_kind,
            binding_key=request.binding_key,
            canonical_shared_root=request.canonical_shared_root,
            registry_revision=request.registry_revision,
            delegator_principal=request.delegator_principal,
            binding_enabled=request.binding_enabled,
            source_revisions=dict(request.source_revisions),
            deadline_mono=deadline,
            payload=request.payload,
        )
        encoded_req = self._codec.encode_bytes(
            RequestEnvelope[contract.request_payload_type],  # type: ignore[valid-type]
            envelope,
            max_bytes=req_limit,
        )
        writer = FrameWriter()
        writer.enqueue(0, encoded_req, max_frame_bytes=req_limit)
        reader = FrameReader(max_frame_bytes=res_limit)

        parent_sock: socket.socket | None = None
        child_sock: socket.socket | None = None
        proc: subprocess.Popen[bytes] | None = None
        scope: ProcessScope | None = None
        start_ticks: int | None = None
        selector: selectors.BaseSelector | None = None
        reaped = False
        deferred_tracked = False

        try:
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            parent_sock.setblocking(False)
            os.set_inheritable(parent_sock.fileno(), False)
            os.set_inheritable(child_sock.fileno(), True)

            cmd = list(self._command_builder(self._runtime_root, child_sock.fileno()))
            proc = subprocess.Popen(
                cmd,
                pass_fds=(child_sock.fileno(),),
                close_fds=True,
                env=self._worker_env,
            )
            _safe_close_socket(child_sock)
            child_sock = None

            scope = current_process_scope()
            observed = observe_process_identity(proc.pid)
            start_ticks = observed.stat.start_time_ticks if observed.state == "present" and observed.stat else None

            selector = selectors.DefaultSelector()
            events_mask = selectors.EVENT_READ | selectors.EVENT_WRITE
            selector.register(parent_sock, events_mask)

            frames: list[tuple[int, bytes]] = []
            eof_seen = False
            while not frames and not eof_seen:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    _safe_close_socket(parent_sock)
                    parent_sock = None
                    reaped = _bounded_kill_and_reap(
                        proc,
                        scope=scope,
                        start_ticks=start_ticks,
                        budget_seconds=_ONESHOT_TIMEOUT_REAP_BUDGET_SECONDS,
                    )
                    if not reaped:
                        _record_deferred_unreaped(self._owner_token, proc, scope, start_ticks)
                        deferred_tracked = True
                    return self._failure_event(
                        request,
                        executor_epoch=executor_epoch,
                        mutating=mutating,
                        authority_status=AuthorityStatus.CURRENT,
                        reason=IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(),
                        started_mono=started_mono,
                    )

                ready = selector.select(timeout=remaining)
                if not ready:
                    continue

                for _key, mask in ready:
                    if (mask & selectors.EVENT_WRITE) != 0 and writer.has_pending_bytes:
                        try:
                            flushed = writer.flush(parent_sock)
                        except OSError:
                            return self._failure_event(
                                request,
                                executor_epoch=executor_epoch,
                                mutating=mutating,
                                authority_status=AuthorityStatus.CURRENT,
                                reason=IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref(),
                                started_mono=started_mono,
                            )
                        if flushed:
                            selector.modify(parent_sock, selectors.EVENT_READ)

                    if (mask & selectors.EVENT_READ) != 0:
                        while True:
                            try:
                                chunk = parent_sock.recv(_RECV_CHUNK_BYTES)
                            except BlockingIOError:
                                break
                            except OSError as exc:
                                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                                    break
                                return self._failure_event(
                                    request,
                                    executor_epoch=executor_epoch,
                                    mutating=mutating,
                                    authority_status=AuthorityStatus.CURRENT,
                                    reason=IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref(),
                                    started_mono=started_mono,
                                )
                            if chunk == b"":
                                eof_seen = True
                                break
                            try:
                                received = reader.feed(chunk)
                            except FrameProtocolError:
                                return self._failure_event(
                                    request,
                                    executor_epoch=executor_epoch,
                                    mutating=mutating,
                                    authority_status=AuthorityStatus.CURRENT,
                                    reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                                    started_mono=started_mono,
                                )
                            if received:
                                frames.extend(received)
                                break

            if not frames:
                try:
                    reader.on_eof()
                except FrameTruncatedError:
                    reason = IsolationReasonCode.WORKER_FRAME_TRUNCATED.to_ref()
                else:
                    reason = IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref()
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=reason,
                    started_mono=started_mono,
                )

            if len(frames) != 1 or reader.has_buffered_bytes:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                    started_mono=started_mono,
                )

            has_trailing = False
            try:
                peeked = parent_sock.recv(1, socket.MSG_PEEK)
                has_trailing = peeked != b""
            except BlockingIOError:
                has_trailing = False
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    has_trailing = False
            if has_trailing:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                    started_mono=started_mono,
                )

            frame_flags, frame_payload = frames[0]
            if (frame_flags & FRAME_FLAG_RESPONSE) == 0:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                    started_mono=started_mono,
                )

            if start_ticks is None:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.RESPONSE_IDENTITY_MISMATCH.to_ref(),
                    started_mono=started_mono,
                )

            try:
                raw_obj = self._codec.strict_json.decode_bytes(
                    frame_payload,
                    max_bytes=res_limit,
                    record_type="ResponseEnvelope",
                )
            except (RecordSizeError, StrictJsonError):
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref(),
                    started_mono=started_mono,
                )
            if type(raw_obj) is not dict:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref(),
                    started_mono=started_mono,
                )

            try:
                _verify_raw_response_identity(
                    raw_obj,
                    expected_envelope=envelope,
                    expected_slot_index=None,
                    expected_worker_pid=proc.pid,
                    expected_worker_start_ticks=start_ticks,
                )
            except IdentityMismatchError as exc:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.STALE_FENCED if exc.authority_stale else AuthorityStatus.CURRENT,
                    reason=exc.reason,
                    started_mono=started_mono,
                )

            res_type = ResponseEnvelope[contract.response_payload_type]  # type: ignore[valid-type]
            try:
                response: ResponseEnvelope[Any] = self._codec.decode_bytes(
                    res_type,
                    frame_payload,
                    max_bytes=res_limit,
                )
                if response.payload is not None:
                    self._codec.encode_bytes(
                        contract.response_payload_type,
                        response.payload,
                        max_bytes=contract.max_response_bytes,
                    )
            except CodecError:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref(),
                    started_mono=started_mono,
                )

            try:
                verify_response_identity(
                    response,
                    expected_envelope=envelope,
                    expected_slot_index=None,
                    expected_worker_pid=proc.pid,
                    expected_worker_start_ticks=start_ticks,
                )
            except IdentityMismatchError as exc:
                return self._failure_event(
                    request,
                    executor_epoch=executor_epoch,
                    mutating=mutating,
                    authority_status=AuthorityStatus.STALE_FENCED if exc.authority_stale else AuthorityStatus.CURRENT,
                    reason=exc.reason,
                    started_mono=started_mono,
                )

            latency_ms = max(0.0, (time.monotonic() - started_mono) * 1000.0)
            return PortEvent(
                request_id=request.request_id,
                tx_id=request.tx_id,
                operation_kind=request.operation_kind,
                binding_key=request.binding_key,
                executor_epoch=executor_epoch,
                registry_revision=request.registry_revision,
                authority_status=response.authority_status,
                effect_status=response.effect_status,
                reason=response.reason,
                payload=response.payload,
                worker_slot=None,
                latency_ms=latency_ms,
            )
        finally:
            if selector is not None:
                try:
                    selector.close()
                except OSError:
                    pass
            _safe_close_socket(child_sock)
            _safe_close_socket(parent_sock)
            if not reaped and not deferred_tracked and proc is not None:
                reaped = _bounded_kill_and_reap(
                    proc,
                    scope=scope,
                    start_ticks=start_ticks,
                    budget_seconds=max(
                        _ONESHOT_TIMEOUT_REAP_BUDGET_SECONDS,
                        min(_ONESHOT_REAP_TIMEOUT_SECONDS, deadline - time.monotonic()),
                    ),
                )
                if not reaped:
                    _record_deferred_unreaped(self._owner_token, proc, scope, start_ticks)


def run_isolated_readonly_json(
    command: Sequence[str],
    request_payload: Mapping[str, Any],
    *,
    timeout_seconds: float | None = None,
    deadline_mono: float | None = None,
    max_request_bytes: int = 65_536,
    max_response_bytes: int = 262_144,
    env: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Run a read-only helper command over one AF_UNIX socketpair frame bounded by one deadline.

    Supply either ``deadline_mono`` (preferred absolute ``time.monotonic()`` deadline) or
    ``timeout_seconds`` (positive finite duration). Returns ``(response_dict, timed_out, error_detail)``.
    Never touches stdin/stdout/stderr of the parent process. On expiry or late reply, discards the
    reply and performs zero-budget non-blocking kill/reap via the shared deferred-reap queue.
    """
    if deadline_mono is not None:
        if (
            type(deadline_mono) is bool
            or not isinstance(deadline_mono, (int, float))
            or not math.isfinite(deadline_mono)
        ):
            raise ValueError(f"deadline_mono must be finite, got {deadline_mono!r}.")
        deadline = float(deadline_mono)
    elif timeout_seconds is not None:
        deadline = time.monotonic() + _require_positive_finite(timeout_seconds, "timeout_seconds")
    else:
        raise ValueError("Either deadline_mono or timeout_seconds must be provided.")

    if time.monotonic() >= deadline:
        return None, True, "isolated setup timed out"

    _reap_deferred_entries(budget_seconds=0.0)

    json_codec = StrictJsonCodec(max_depth=32)
    encoded_req = json_codec.encode_canonical_bytes(
        dict(request_payload), max_bytes=max_request_bytes, record_type="setup_req"
    )
    writer = FrameWriter()
    writer.enqueue(0, encoded_req, max_frame_bytes=max_request_bytes)
    reader = FrameReader(max_frame_bytes=max_response_bytes)

    parent_sock: socket.socket | None = None
    child_sock: socket.socket | None = None
    proc: subprocess.Popen[bytes] | None = None
    scope: ProcessScope | None = None
    start_ticks: int | None = None
    selector: selectors.BaseSelector | None = None
    reaped = False
    deferred_tracked = False

    def _timeout_cleanup() -> tuple[None, bool, str]:
        nonlocal parent_sock, reaped, deferred_tracked
        _safe_close_socket(parent_sock)
        parent_sock = None
        # Zero-budget reap after expiry: signal and poll once without sleeping, defer if still alive.
        reaped = _bounded_kill_and_reap(
            proc,
            scope=scope,
            start_ticks=start_ticks,
            budget_seconds=0.0,
        )
        if not reaped and proc is not None:
            _record_deferred_unreaped(_READONLY_HELPER_OWNER_TOKEN, proc, scope, start_ticks)
            deferred_tracked = True
        return None, True, "isolated setup timed out"

    try:
        if time.monotonic() >= deadline:
            return None, True, "isolated setup timed out"

        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        parent_sock.setblocking(False)
        os.set_inheritable(parent_sock.fileno(), False)
        os.set_inheritable(child_sock.fileno(), True)

        cmd = list(command)
        cmd.append(str(child_sock.fileno()))
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(child_sock.fileno(),),
            close_fds=True,
            env=None if env is None else dict(env),
        )
        _safe_close_socket(child_sock)
        child_sock = None

        scope = current_process_scope()
        observed = observe_process_identity(proc.pid)
        start_ticks = observed.stat.start_time_ticks if observed.state == "present" and observed.stat else None

        selector = selectors.DefaultSelector()
        selector.register(parent_sock, selectors.EVENT_READ | selectors.EVENT_WRITE)

        frames: list[tuple[int, bytes]] = []
        eof_seen = False
        while not frames and not eof_seen:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return _timeout_cleanup()
            ready = selector.select(timeout=remaining)
            if not ready:
                continue
            for _key, mask in ready:
                if (mask & selectors.EVENT_WRITE) != 0 and writer.has_pending_bytes:
                    try:
                        flushed = writer.flush(parent_sock)
                    except OSError as exc:
                        return None, False, f"isolated setup write failed: {exc}"
                    if flushed:
                        selector.modify(parent_sock, selectors.EVENT_READ)
                if (mask & selectors.EVENT_READ) != 0:
                    while True:
                        try:
                            chunk = parent_sock.recv(_RECV_CHUNK_BYTES)
                        except BlockingIOError:
                            break
                        except OSError as exc:
                            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                                break
                            return None, False, f"isolated setup read failed: {exc}"
                        if chunk == b"":
                            eof_seen = True
                            break
                        try:
                            received = reader.feed(chunk)
                        except FrameProtocolError as exc:
                            return None, False, f"isolated setup frame error: {exc}"
                        if received:
                            frames.extend(received)
                            break

        if time.monotonic() >= deadline:
            return _timeout_cleanup()
        if not frames:
            try:
                reader.on_eof()
            except FrameTruncatedError:
                return None, False, "isolated setup frame truncated"
            return None, False, "isolated setup exited without response"
        if len(frames) != 1 or reader.has_buffered_bytes:
            return None, False, "isolated setup returned unexpected extra frames"
        frame_flags, frame_payload = frames[0]
        if (frame_flags & FRAME_FLAG_RESPONSE) == 0:
            return None, False, "isolated setup response missing response flag"
        try:
            decoded = json_codec.decode_bytes(frame_payload, max_bytes=max_response_bytes, record_type="setup_res")
        except (RecordSizeError, StrictJsonError) as exc:
            return None, False, f"isolated setup response invalid: {exc}"
        if type(decoded) is not dict:
            return None, False, "isolated setup response must be a JSON object"
        # Final deadline check immediately before accepting decoded response.
        if time.monotonic() >= deadline:
            return _timeout_cleanup()
        return decoded, False, None
    finally:
        if selector is not None:
            try:
                selector.close()
            except OSError:
                pass
        _safe_close_socket(child_sock)
        _safe_close_socket(parent_sock)
        if not reaped and not deferred_tracked and proc is not None:
            reaped = _bounded_kill_and_reap(
                proc,
                scope=scope,
                start_ticks=start_ticks,
                budget_seconds=max(0.0, min(_ONESHOT_REAP_TIMEOUT_SECONDS, deadline - time.monotonic())),
            )
            if not reaped:
                _record_deferred_unreaped(_READONLY_HELPER_OWNER_TOKEN, proc, scope, start_ticks)


__all__ = (
    "OneShotCommandBuilder",
    "OneShotIsolatedPort",
    "run_isolated_readonly_json",
)
