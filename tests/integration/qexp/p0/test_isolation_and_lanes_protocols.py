"""P0 fault-injection invariants for core isolation framing, slot pools, and local write lanes.

Verifies all four RM-07 end-to-end redlines plus Wave 0 deferral closures (ST-07, ST-09)
using real Linux sockets, real subprocesses, real ``os.fsync`` stalls, and zero
``setuptools`` / ``rich`` dependencies:

1. Redline #1: ``AF_UNIX SOCK_STREAM`` shrunk ``SO_SNDBUF``/``SO_RCVBUF`` short writes &
   partial reads, 1-byte fragmented header/payload, half-frame EOF, CRC bit-flip,
   100 MiB header rejection at 16B, and trailing garbage byte ``SIGKILL`` zero-reuse.
2. Redline #2: 2-hang & 4-hang real blocked worker subprocesses surviving control-plane
   restart without ever exceeding 4 slots, single-slot recovery on ``poll()``, and
   ``<= 3.0s`` bounded 4-step shutdown.
3. Redline #3: Real concurrent 20.0s blocked ``os.fsync`` injected into both
   ``LocalCommitLane`` and ``TelemetryWriter`` with mid-flight ``epoch`` switch:
   ``< 1.0s`` healthy worker progress, ``LOCAL_COMMIT_LANE_STALLED`` degraded state,
   ``BusyLockYield`` in ``< 0.05s``, ``< 1.0s`` bounded shutdown responsiveness,
   ``StaleGateCompletion(must_reconcile_tx=True)`` with zero worker bytes and zero
   capacity release, and monotonic ``TelemetryWriter`` coalescing.
4. Redline #4: Real ``runner -> guardian -> child + grandchild`` dual-gate zero-nested
   launch, ``assert_lock_stack_empty()`` in ``consume_launch``, mock-Agent kill survival,
   runner ``SIGKILL`` triggering ``PR_SET_PDEATHSIG(SIGUSR1)`` to kill the full process
   group within ``< 2s``, and fresh ``python -I`` zero-``machine`` import isolation.
5. Wave 0 closures: ``ST-07`` (``SchemaCodec`` vs ``StrictJsonCodec(max_depth=16)``
   canonical parity and rejection parity) and ``ST-09`` (``ProjectRegistry.upsert_binding``
   rejecting leaf and intermediate symlinked shared roots with ``UNCANONICAL_SHARED_ROOT``).
"""

from __future__ import annotations

import errno
import gc
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import textwrap
import threading
import time
import tracemalloc
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any

import pytest

from qqtools.plugins.qexp.agent import local_lanes as local_lanes_mod
from qqtools.plugins.qexp.agent.local_lanes import (
    AdmissionDecision,
    LocalCommitCompletion,
    LocalCommitLane,
    LocalCommitOp,
    TelemetryWriter,
)
from qqtools.plugins.qexp.agent.state import IdleCommitKey, LocalCommitKind
from qqtools.plugins.qexp.agent.telemetry import TELEMETRY_MAX_BYTES, AgentReasonCode, agent_reason
from qqtools.plugins.qexp.execution.evidence import read_exit, read_registration
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, probe_process_group, probe_wrapper_process
from qqtools.plugins.qexp.isolation import (
    FRAME_HEADER_FORMAT,
    FRAME_HEADER_SIZE,
    FRAME_MAGIC,
    MAX_FRAME_BYTES,
    OPERATION_CONTRACTS,
    PROTOCOL_VERSION,
    SHUTDOWN_TOTAL_BUDGET_SECONDS,
    WORKER_SLOT_CAPACITY,
    AuthoritySnapshot,
    BindingKey,
    CodecDepthError,
    CodecDuplicateKeyError,
    CodecSizeError,
    CodecValueError,
    CommitClaimRequestPayload,
    CommitSendGate,
    ContractViolationError,
    EpochFenceStore,
    FrameProtocolError,
    FrameReader,
    FrameTruncatedError,
    FrameWriter,
    IntRange,
    IsolationReasonCode,
    MappingRule,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PooledWorkerPort,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishMachineSnapshotResponsePayload,
    RequestEnvelope,
    SchemaCodec,
    SendGateTicket,
    SlotLockTable,
    SlotOwnerTag,
    SlotState,
    StaleGateCompletion,
    StrRule,
    TupleRule,
    ValidateAndRenewRegistrationRequestPayload,
    ValidateAndRenewRegistrationResponsePayload,
    WorkerSandbox,
    encode_slot_tag,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Incarnation,
    InstanceId,
    LaunchId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    AgentLifecycleStore,
    BusyLockYield,
    CapacityLedger,
    IdleInstanceId,
    LocalResponsibilityState,
    MachineIdentity,
    MachinePaths,
    MachineReasonCode,
    ProjectBinding,
    ProjectRegistry,
    ProvisionalReserveRequest,
    RegistryError,
    RegistrySnapshot,
)
from qqtools.plugins.qexp.storage import (
    RecordSizeError,
    StrictJsonCodec,
    StrictJsonError,
    canonical_json_digest,
    os_env,
    read_json_limited,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_RUNTIME_ID = RuntimeId("a" * 64)
_INSTANCE_ID = InstanceId("b" * 32)
_DIGEST = Digest("c" * 64)
_MACHINE = MachineName("m1")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_GEN_1 = Incarnation("gen-1")
_CAPS = PrincipalCapabilities.MUTATE_CAPACITY | PrincipalCapabilities.PUBLISH_EXECUTION_STATE
_TX_1 = TxId("tx-g15-1")
_REQ_1 = RequestId("req-g15-1")
_OP_1 = OperationId("op-g15-1")
_OP_2 = OperationId("op-g15-2")
_SHARED_PLACEHOLDER = Path("/mnt/shared/proj-a/.qexp")


def _binding(project: str, gen: str = "gen-1") -> BindingKey:
    return BindingKey(runtime_id=_RUNTIME_ID, project_id=ProjectId(project), binding_gen=Incarnation(gen))


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    return env


def _write_script(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return script


def _pool_script_builder(script: Path, *extra_args: str):
    def _build(runtime_root: Path, channel_fd: int, slot_fd: int, slot_index: int) -> tuple[str, ...]:
        return (
            sys.executable,
            str(script),
            str(runtime_root),
            str(channel_fd),
            str(slot_fd),
            str(slot_index),
            *extra_args,
        )

    return _build


def _wait_for(predicate, *, timeout_s: float = 5.0, interval_s: float = 0.01) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    raise AssertionError(f"condition did not become true within {timeout_s}s")


def _wait_for_file(path: Path, *, timeout_s: float = 10.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            if content:
                return content
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for non-empty file {path}")


def _poll_until_event(sandbox: WorkerSandbox, *, timeout_s: float = 5.0) -> PortEvent[Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        event = sandbox.poll()
        if event is not None:
            return event
        time.sleep(0.005)
    raise AssertionError(f"WorkerSandbox did not yield a PortEvent within {timeout_s}s (state={sandbox.state})")


def _wait_for_free(sandbox: WorkerSandbox, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        sandbox.poll()
        if sandbox.state is SlotState.FREE:
            return
        time.sleep(0.01)
    raise AssertionError(f"WorkerSandbox did not return to FREE within {timeout_s}s (state={sandbox.state})")


def _poll_until_events(port: PooledWorkerPort, count: int = 1, *, timeout_s: float = 5.0) -> list[PortEvent[Any]]:
    collected: list[PortEvent[Any]] = []
    deadline = time.monotonic() + timeout_s
    while len(collected) < count and time.monotonic() < deadline:
        batch = port.poll(max_events=count - len(collected))
        if batch:
            collected.extend(batch)
        else:
            time.sleep(0.005)
    assert len(collected) == count, f"Expected {count} events, got {len(collected)} within {timeout_s}s"
    return collected


def _wait_for_completion(lane: LocalCommitLane, *, timeout_s: float = 25.0) -> LocalCommitCompletion:
    poller = select.poll()
    poller.register(lane.wake_fd(), select.POLLIN)
    deadline = time.monotonic() + timeout_s
    while True:
        remaining_ms = max(0, int((deadline - time.monotonic()) * 1_000))
        events = poller.poll(remaining_ms)
        if events:
            batch = lane.drain_completions()
            if batch:
                assert len(batch) == 1
                return batch[0]
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for LocalCommitLane completion within {timeout_s}s")


def _make_claim_envelope(
    *,
    epoch: int = 1,
    request_id: str = "req-claim-g15",
    tx_id: str = "tx-claim-g15",
) -> RequestEnvelope[CommitClaimRequestPayload]:
    return RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(epoch),
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.COMMIT_CLAIM,
        binding_key=_binding("proj-iso"),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions={},
        deadline_mono=time.monotonic() + 2.0,
        payload=CommitClaimRequestPayload(
            task_id=_TASK_ID,
            acquisition_id=AcquisitionId("acq-iso-1"),
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(Revision(0)),
            claim_digest=_DIGEST,
            gpu_ids=(0,),
            cpu_count=1,
        ),
    )


def _make_observe_request(
    project: str,
    *,
    request_id: str,
    tx_id: str,
) -> PortRequest[ObserveScopeStateRequestPayload]:
    return PortRequest(
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=_binding(project),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        actor_capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
        binding_enabled=True,
        source_revisions={},
        payload=ObserveScopeStateRequestPayload(scope_kind="quiescence"),
    )


def _make_renew_request(
    project: str,
    *,
    request_id: str,
    tx_id: str,
    action: str = "renew",
) -> PortRequest[ValidateAndRenewRegistrationRequestPayload]:
    return PortRequest(
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
        binding_key=_binding(project),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        actor_capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
        binding_enabled=True,
        source_revisions={},
        payload=ValidateAndRenewRegistrationRequestPayload(
            action=action,  # type: ignore[arg-type]
            machine_name=_MACHINE,
            expected_registration_gen=_GEN_1,
            expected_revision=ExpectedRevision(Revision(1)),
        ),
    )


def _make_stop_snapshot_request(
    project: str,
    *,
    request_id: str,
    tx_id: str,
) -> PortRequest[PublishMachineSnapshotRequestPayload]:
    return PortRequest(
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        binding_key=_binding(project),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        actor_capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
        binding_enabled=True,
        source_revisions={},
        payload=PublishMachineSnapshotRequestPayload(
            machine_name=_MACHINE,
            instance_id=_INSTANCE_ID,
            snapshot_seq=Revision(1),
            stop_snapshot=True,
            observed_at="2026-12-21T00:00:00Z",
        ),
    )


def _make_ledger(root: Path) -> tuple[MachinePaths, RuntimeId, CapacityLedger]:
    paths = MachinePaths.resolve(root, allow_volatile_for_test=True)
    paths.ensure_layout()
    identity = MachineIdentity(paths).load_or_initialize()
    lifecycle_res = AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=identity.runtime_id,
        registry_revision=Revision(0),
        blocking=True,
    )
    assert not isinstance(lifecycle_res, BusyLockYield)
    ledger = CapacityLedger(paths, runtime_id=identity.runtime_id)
    summary = ledger.run_cold_start_census(blocking=True)
    assert not isinstance(summary, BusyLockYield)
    assert summary.census_complete
    ledger.initialize_preemptible_lease_slot(capabilities=_CAPS)
    return paths, identity.runtime_id, ledger


def _make_reserve_req(
    acq_id: AcquisitionId,
    *,
    gpu_id: int = 0,
    task_id: TaskId = _TASK_ID,
) -> ProvisionalReserveRequest:
    return ProvisionalReserveRequest(
        project_id=ProjectId("proj-a"),
        shared_root=_SHARED_PLACEHOLDER,
        machine_name=_MACHINE,
        binding_generation=_GEN_1,
        task_id=task_id,
        group_name=None,
        lane="gpu",
        gpu_ids=(gpu_id,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=1,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(5),
        acquisition_id=acq_id,
    )


def _pack_frame(flags: int, payload: bytes) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, flags, len(payload), crc) + payload


_RAW_FAULT_WORKER_BODY = """
    import json, os, socket, struct, sys, time, zlib
    from qqtools.plugins.qexp.isolation.codec import (
        FRAME_FLAG_RESPONSE,
        FRAME_HEADER_FORMAT,
        FRAME_MAGIC,
        PROTOCOL_VERSION,
        FrameReader,
    )
    from qqtools.plugins.qexp.storage.os_env import observe_process_identity

    channel_fd = int(sys.argv[2])
    slot_fd = int(sys.argv[3])
    slot_index = int(sys.argv[4])
    fault = sys.argv[5]
    os.set_inheritable(slot_fd, False)
    sock = socket.socket(fileno=channel_fd)
    sock.setblocking(True)
    reader = FrameReader()
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        frames = reader.feed(chunk)
        if frames:
            req = json.loads(frames[0][1].decode("utf-8"))
            break
    pid = os.getpid()
    ticks = observe_process_identity(pid).stat.start_time_ticks
    res_obj = {
        "protocol_version": PROTOCOL_VERSION,
        "runtime_id": req["runtime_id"],
        "executor_epoch": req["executor_epoch"],
        "request_id": req["request_id"],
        "tx_id": req["tx_id"],
        "operation_kind": req["operation_kind"],
        "binding_key": req["binding_key"],
        "registry_revision": req["registry_revision"],
        "worker_slot": slot_index,
        "worker_pid": pid,
        "worker_start_ticks": ticks,
        "authority_status": "current",
        "effect_status": "committed",
        "reason": None,
        "worker_retiring": False,
        "payload": None,
    }
    payload = json.dumps(res_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    if fault == "crc_corrupt":
        flipped = bytearray(payload)
        flipped[len(flipped) // 2] ^= 0x01
        payload = bytes(flipped)
    header = struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, FRAME_FLAG_RESPONSE, len(payload), crc)
    frame = header + payload
    if fault == "half_frame_eof":
        sock.sendall(frame[:20])
        sock.close()
    elif fault == "trailing_byte":
        sock.sendall(frame + b"X")
        time.sleep(30.0)
    else:
        sock.sendall(frame)
        time.sleep(30.0)
    os.close(slot_fd)
"""

_POOL_WORKER_BODY = """
    import os, socket, sys, time
    from pathlib import Path
    from qqtools.plugins.qexp.isolation.contracts import (
        ObserveScopeStateResponsePayload,
        OperationKind,
        PublishMachineSnapshotResponsePayload,
        ValidateAndRenewRegistrationResponsePayload,
    )
    from qqtools.plugins.qexp.isolation.worker import (
        HandlerRegistry,
        HandlerResult,
        WorkerRuntime,
    )
    from qqtools.plugins.qexp.kernel import EffectStatus, Incarnation, ProofVerdict, Revision

    runtime_root = Path(sys.argv[1])
    channel_fd = int(sys.argv[2])
    slot_fd = int(sys.argv[3])
    slot_index = int(sys.argv[4])
    marker_dir = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    hang_projects = set(sys.argv[6].split(",")) if len(sys.argv) > 6 and sys.argv[6] else set()
    req_log = Path(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] else None

    def _record_and_maybe_hang(env):
        if req_log is not None:
            req_log.parent.mkdir(parents=True, exist_ok=True)
            with req_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{env.operation_kind.value}:{env.request_id.value}\\n")
        proj = env.binding_key.project_id.value
        if proj in hang_projects:
            if marker_dir is not None:
                marker_dir.mkdir(parents=True, exist_ok=True)
                (marker_dir / f"{proj}.ready").write_text(str(os.getpid()), encoding="utf-8")
            time.sleep(60.0)

    def noop(env, actor, fence, budget):
        _record_and_maybe_hang(env)
        return HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT)

    def handle_renew(env, actor, fence, budget):
        _record_and_maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED if env.payload.action == "renew" else EffectStatus.PROVEN_NO_EFFECT,
            payload=ValidateAndRenewRegistrationResponsePayload(
                action=env.payload.action,
                machine_name=env.payload.machine_name,
                registration_gen=Incarnation("gen-1"),
                registration_revision=Revision(1),
                eligible=True,
                lease_expires_at="2026-12-21T01:00:00Z",
            ),
        )

    def handle_observe(env, actor, fence, budget):
        _record_and_maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(
                scope_kind=env.payload.scope_kind,
                verdict=ProofVerdict.VERIFIED,
                quiescent=True,
            ),
        )

    def handle_snapshot(env, actor, fence, budget):
        _record_and_maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=PublishMachineSnapshotResponsePayload(
                machine_name=env.payload.machine_name,
                accepted_snapshot_seq=env.payload.snapshot_seq,
                published_at="2026-12-21T00:00:01Z",
            ),
        )

    reg = HandlerRegistry()
    for kind in OperationKind:
        if kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
            reg.register(kind, handle_renew)
        elif kind is OperationKind.OBSERVE_SCOPE_STATE:
            reg.register(kind, handle_observe)
        elif kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            reg.register(kind, handle_snapshot)
        else:
            reg.register(kind, noop)
    runtime = WorkerRuntime(runtime_root, reg.freeze())
    sock = socket.socket(fileno=channel_fd)
    raise SystemExit(runtime.serve_pool(sock, slot_fd=slot_fd, slot_index=slot_index))
"""


def _spawn_unverified_slot_holder(
    table: SlotLockTable,
    slot_index: int,
    holder_script: Path,
    release_file: Path,
    *,
    binding_key: BindingKey | None = None,
) -> subprocess.Popen[bytes]:
    tag = SlotOwnerTag(
        protocol_version=PROTOCOL_VERSION,
        phase="spawning",
        slot_index=slot_index,
        executor_epoch=Epoch(1),
        owner_instance_id=_INSTANCE_ID,
        binding_key=binding_key,
    )
    slot_fd = table.try_acquire_free_slot(slot_index, initial_tag=encode_slot_tag(tag))
    assert slot_fd is not None
    os.set_inheritable(slot_fd, True)
    try:
        return subprocess.Popen(
            [sys.executable, str(holder_script), str(slot_fd), str(release_file)],
            pass_fds=(slot_fd,),
            close_fds=True,
            env=_child_env(),
        )
    finally:
        os.close(slot_fd)


# ---------------------------------------------------------------------------
# Redline #1: AF_UNIX SOCK_STREAM Small Buffers, Framing Faults & SIGKILL
# ---------------------------------------------------------------------------


def test_redline1_af_unix_small_buffer_framing_corruption_and_trailing_byte_sigkill(tmp_path: Path) -> None:
    """Prove QXP2 framing resilience on shrunk SOCK_STREAM buffers and zero-reuse SIGKILL on faults."""
    # Part A: Shrunk SO_SNDBUF / SO_RCVBUF forces genuine kernel short writes & partial reads.
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sender.setblocking(False)
        receiver.setblocking(False)
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        actual_snd = sender.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
        actual_rcv = receiver.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        payload_size = max(60_000, min(MAX_FRAME_BYTES - FRAME_HEADER_SIZE, (actual_snd + actual_rcv) * 4))
        large_payload = (b'{"blob":"' + (b"x" * (payload_size - 11)) + b'"}')[:payload_size]

        writer = FrameWriter()
        reader = FrameReader(max_frame_bytes=MAX_FRAME_BYTES)
        writer.enqueue(0, large_payload, max_frame_bytes=MAX_FRAME_BYTES)

        # First flush before receiver drains MUST short-write and leave queued bytes pending.
        first_flushed = writer.flush(sender)
        assert first_flushed is False
        assert writer.has_pending_bytes is True

        flush_calls = 1
        recv_chunks = 0
        partial_reads = 0
        decoded_frames: list[tuple[int, bytes]] = []
        deadline = time.monotonic() + 5.0
        while (writer.has_pending_bytes or not decoded_frames) and time.monotonic() < deadline:
            if writer.has_pending_bytes:
                flush_calls += 1
                writer.flush(sender)
            progressed = False
            while True:
                try:
                    chunk = receiver.recv(4096)
                except BlockingIOError:
                    break
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        break
                    raise
                if not chunk:
                    break
                progressed = True
                recv_chunks += 1
                batch = reader.feed(chunk)
                if batch:
                    decoded_frames.extend(batch)
                else:
                    partial_reads += 1
            if not progressed and (writer.has_pending_bytes or not decoded_frames):
                select.select([receiver], [sender] if writer.has_pending_bytes else [], [], 0.05)

        assert flush_calls >= 2
        assert recv_chunks >= 2
        assert partial_reads >= 1
        assert decoded_frames == [(0, large_payload)]
        assert reader.has_buffered_bytes is False
        reader.on_eof()
    finally:
        sender.close()
        receiver.close()

    # Part B: 1-byte incremental fragmented header + payload succeeds cleanly.
    small_payload = b'{"ok":true}'
    small_frame = _pack_frame(0, small_payload)
    frag_reader = FrameReader()
    out: list[tuple[int, bytes]] = []
    for idx in range(len(small_frame)):
        emitted = frag_reader.feed(small_frame[idx : idx + 1])
        if idx < len(small_frame) - 1:
            assert emitted == []
            assert frag_reader.has_buffered_bytes is True
        else:
            out.extend(emitted)
    assert out == [(0, small_payload)]
    assert frag_reader.has_buffered_bytes is False

    # Part C: Half-frame EOF raises FrameTruncatedError.
    trunc_reader = FrameReader()
    assert trunc_reader.feed(small_frame[: FRAME_HEADER_SIZE + len(small_payload) // 2]) == []
    with pytest.raises(FrameTruncatedError):
        trunc_reader.on_eof()

    # Part D: CRC bit-flip raises FrameProtocolError.
    corrupt = bytearray(small_frame)
    corrupt[FRAME_HEADER_SIZE + 2] ^= 0x01
    crc_reader = FrameReader()
    with pytest.raises(FrameProtocolError, match="CRC32"):
        crc_reader.feed(bytes(corrupt))

    # Part E: Malicious 100 MiB header rejected at exactly 16 bytes with zero large allocation.
    evil_header = struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, 0, 100 * 1024 * 1024, 0)
    assert len(evil_header) == FRAME_HEADER_SIZE == 16
    evil_reader = FrameReader()
    tracemalloc.start()
    try:
        with pytest.raises(FrameProtocolError, match="payload_len"):
            evil_reader.feed(evil_header)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < 65_536

    # Part F: Real WorkerSandbox subprocess faults on mutating COMMIT_CLAIM -> UNKNOWN & zero reuse.
    runtime_root = tmp_path / "rt-redline1"
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True)
    table = SlotLockTable(runtime_root)
    script = _write_script(tmp_path, "raw_fault_worker.py", _RAW_FAULT_WORKER_BODY)
    claim_contract = OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM]

    cases = (
        ("trailing_byte", IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR, True),
        ("half_frame_eof", IsolationReasonCode.WORKER_FRAME_TRUNCATED, False),
        ("crc_corrupt", IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR, True),
    )
    for fault, expected_reason, expect_sigkill in cases:
        sb = WorkerSandbox(
            0,
            runtime_root,
            table,
            worker_command_builder=_pool_script_builder(script, fault),
        )
        try:
            assert sb.spawn(executor_epoch=Epoch(1))
            sb.send_request(
                _make_claim_envelope(request_id=f"req-{fault}", tx_id=f"tx-{fault}"),
                contract=claim_contract,
            )
            ev = _poll_until_event(sb)
            assert ev.authority_status is AuthorityStatus.CURRENT
            assert ev.effect_status is EffectStatus.UNKNOWN
            assert ev.reason == expected_reason.to_ref()
            assert ev.payload is None
            assert sb.state is not SlotState.WARM_IDLE
            proc = sb._proc
            _wait_for_free(sb)
            if expect_sigkill:
                assert proc is not None and proc.returncode == -signal.SIGKILL
            assert table.is_slot_occupied(0) is False
        finally:
            sb.close()
            _wait_for_free(sb)


# ---------------------------------------------------------------------------
# Redline #2: 2-Hang & 4-Hang Across Restart + <= 3.0s Bounded Shutdown
# ---------------------------------------------------------------------------


def test_redline2_blocked_workers_survive_restart_cap_four_slots_and_bounded_shutdown(tmp_path: Path) -> None:
    """Prove 2-hang/4-hang restart slot accounting, 4-slot cap, recovery, and <= 3.0s shutdown."""
    worker_script = _write_script(tmp_path, "pool_worker_r2.py", _POOL_WORKER_BODY)
    holder_script = _write_script(
        tmp_path,
        "slot_holder_r2.py",
        """
        import os, sys, time
        from pathlib import Path

        slot_fd = int(sys.argv[1])
        release_file = Path(sys.argv[2])
        os.set_inheritable(slot_fd, False)
        while not release_file.exists():
            time.sleep(0.01)
        os.close(slot_fd)
        """,
    )

    # Part A: 2-hang across abrupt control-plane restart.
    rt_2 = tmp_path / "rt-2hang"
    markers_2 = tmp_path / "markers-2hang"
    old_port = PooledWorkerPort(
        rt_2,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(worker_script, str(markers_2), "proj-p1,proj-p2"),
        worker_env=_child_env(),
    )
    old_epoch = old_port.begin_epoch()
    r1 = old_port.submit(_make_observe_request("proj-p1", request_id="req-p1", tx_id="tx-p1"))
    r2 = old_port.submit(_make_observe_request("proj-p2", request_id="req-p2", tx_id="tx-p2"))
    assert {r1.worker_slot, r2.worker_slot} == {0, 1}
    _wait_for(lambda: (markers_2 / "proj-p1.ready").exists() and (markers_2 / "proj-p2.ready").exists())

    del old_port
    gc.collect()

    new_port = PooledWorkerPort(
        rt_2,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(worker_script, str(markers_2), "proj-p1,proj-p2"),
        worker_env=_child_env(),
    )
    try:
        new_epoch = new_port.begin_epoch()
        assert new_epoch.value > old_epoch.value
        snap = new_port.health_snapshot()
        assert snap.capacity == WORKER_SLOT_CAPACITY
        assert snap.foreign_occupied_slot_count == 2
        assert snap.free_slot_count == 2
        assert snap.envelope == "degraded"

        t_healthy = time.monotonic()
        receipt_b = new_port.submit(_make_observe_request("proj-b", request_id="req-b", tx_id="tx-b"))
        assert receipt_b.worker_slot in (2, 3)
        ev_b = _poll_until_events(new_port, 1, timeout_s=2.0)[0]
        assert time.monotonic() - t_healthy < 2.0
        assert ev_b.authority_status is AuthorityStatus.CURRENT
        assert ev_b.effect_status is EffectStatus.PROVEN_NO_EFFECT

        # Verify pool never exceeds 4 slots even after slots 0 & 1 are reclaimed.
        _wait_for(
            lambda: (new_port.poll(), new_port.health_snapshot().foreign_occupied_slot_count == 0)[1],
            timeout_s=5.0,
        )
        assert new_port.health_snapshot().capacity == WORKER_SLOT_CAPACITY
    finally:
        new_port.close()

    # Part B: 4-hang across restart -> exceeded/0 free, refuse 5th worker, release 1 -> FREE.
    rt_4 = tmp_path / "rt-4hang"
    rel_dir = tmp_path / "rel-4hang"
    rel_dir.mkdir()
    table_4 = SlotLockTable(rt_4)
    rel_files = [rel_dir / f"rel-{i}" for i in range(WORKER_SLOT_CAPACITY)]
    holders: list[subprocess.Popen[bytes]] = []
    for i in range(WORKER_SLOT_CAPACITY):
        holders.append(_spawn_unverified_slot_holder(table_4, i, holder_script, rel_files[i]))

    port_4 = PooledWorkerPort(
        rt_4,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(worker_script),
        worker_env=_child_env(),
    )
    try:
        port_4.begin_epoch()
        snap_4 = port_4.health_snapshot()
        assert snap_4.foreign_occupied_slot_count == 4
        assert snap_4.free_slot_count == 0
        assert snap_4.envelope == "exceeded"

        with pytest.raises(ContractViolationError) as exc_sat:
            port_4.submit(_make_observe_request("proj-5th", request_id="req-5th", tx_id="tx-5th"))
        assert exc_sat.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()

        rel_files[1].write_text("go", encoding="utf-8")
        holders[1].wait(timeout=5.0)
        _wait_for(lambda: (port_4.poll(), port_4.health_snapshot().free_slot_count == 1)[1], timeout_s=5.0)
        mid_4 = port_4.health_snapshot()
        assert mid_4.foreign_occupied_slot_count == 3
        assert mid_4.free_slot_count == 1
        assert mid_4.envelope == "degraded"
        assert mid_4.slot_states[1].state == SlotState.FREE.value

        receipt_rec = port_4.submit(_make_observe_request("proj-rec", request_id="req-rec", tx_id="tx-rec"))
        assert receipt_rec.worker_slot == 1
        assert _poll_until_events(port_4, 1, timeout_s=2.0)[0].effect_status is EffectStatus.PROVEN_NO_EFFECT
    finally:
        for rf in rel_files:
            rf.write_text("go", encoding="utf-8")
        for proc in holders:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5.0)
        port_4.close()

    # Part C: Full 4-step shutdown <= 3.0s under 2 blocked workers (P1, P2).
    rt_sd = tmp_path / "rt-shutdown"
    markers_sd = tmp_path / "markers-shutdown"
    port_sd = PooledWorkerPort(
        rt_sd,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(worker_script, str(markers_sd), "proj-p1,proj-p2"),
        worker_env=_child_env(),
        overdue_seconds=0.15,
    )
    try:
        port_sd.begin_epoch()
        port_sd.submit(_make_observe_request("proj-p1", request_id="req-s1", tx_id="tx-s1"))
        port_sd.submit(_make_observe_request("proj-p2", request_id="req-s2", tx_id="tx-s2"))
        _wait_for(lambda: (markers_sd / "proj-p1.ready").exists() and (markers_sd / "proj-p2.ready").exists())
        _wait_for(lambda: (port_sd.poll(), port_sd.health_snapshot().overdue_worker_count == 2)[1], timeout_s=2.0)

        t0 = time.monotonic()
        port_sd.drain_normal_epoch(grace_seconds=0.5)
        port_sd.begin_stop_epoch(budget_seconds=2.0)
        port_sd.submit(_make_stop_snapshot_request("proj-b", request_id="req-b-stop", tx_id="tx-b-stop"))
        ev_stop = _poll_until_events(port_sd, 1, timeout_s=2.0)[0]
        assert ev_stop.effect_status is EffectStatus.COMMITTED
        assert isinstance(ev_stop.payload, PublishMachineSnapshotResponsePayload)
        summary = port_sd.end_stop_epoch()
        final_health = port_sd.close()
        total_elapsed = time.monotonic() - t0

        assert total_elapsed <= SHUTDOWN_TOTAL_BUDGET_SECONDS == 3.0
        assert summary.published_projects == (ProjectId("proj-b"),)
        assert set(summary.skipped_blocked_projects) == {ProjectId("proj-p1"), ProjectId("proj-p2")}
        assert summary.timed_out is False
        assert final_health.epoch_active is False
    finally:
        port_sd.close()


# ---------------------------------------------------------------------------
# Redline #3: Real 20.0s Blocked fsync in LocalCommitLane & TelemetryWriter
# ---------------------------------------------------------------------------


def test_redline3_real_20s_fsync_stall_isolation_epoch_flip_and_telemetry_monotonicity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inject real concurrent 20.0s os.fsync stalls into LocalCommitLane and TelemetryWriter."""
    paths_1, runtime_id_1, ledger_1 = _make_ledger(tmp_path / "machine-rt-1")
    paths_2, runtime_id_2, ledger_2 = _make_ledger(tmp_path / "machine-rt-2")
    iso_rt = tmp_path / "iso-rt"
    req_log = tmp_path / "healthy-worker-reqs.log"
    worker_script = _write_script(tmp_path, "pool_worker_r3.py", _POOL_WORKER_BODY)

    pooled = PooledWorkerPort(
        iso_rt,
        runtime_id=runtime_id_1,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(worker_script, "", "", str(req_log)),
        worker_env=_child_env(),
    )
    lane_1 = LocalCommitLane(ledger_1, slow_threshold_s=1.0)
    writer_1 = TelemetryWriter(paths_1)
    lane_2: LocalCommitLane | None = None
    writer_2: TelemetryWriter | None = None

    real_lane_submit = lane_1.submit
    lane_submit_calls = 0

    def _spying_submit(*args: Any, **kwargs: Any) -> bool:
        nonlocal lane_submit_calls
        lane_submit_calls += 1
        return real_lane_submit(*args, **kwargs)

    monkeypatch.setattr(lane_1, "submit", _spying_submit)

    acq_id = AcquisitionId("acq-g15-slow")
    other_acq_id = AcquisitionId("acq-g15-busy")
    suppressed_reserve_acq = AcquisitionId("acq-g15-suppressed-reserve")
    suppressed_gate_acq = AcquisitionId("acq-g15-suppressed-gate")
    suppressed_idle_id = IdleInstanceId("idle-g15-suppressed")
    recovered_acq = AcquisitionId("acq-g15-recovered")
    bkey_1 = BindingKey(runtime_id=runtime_id_1, project_id=ProjectId("proj-a"), binding_gen=_GEN_1)
    bkey_2 = BindingKey(runtime_id=runtime_id_2, project_id=ProjectId("proj-s"), binding_gen=_GEN_1)

    real_fsync = os.fsync
    real_replace = local_lanes_mod.atomic_replace_json
    hook_lock = threading.Lock()
    pending_lane_hook: dict[str, Any] | None = None
    pending_writer_hook: dict[str, Any] | None = None

    lane1_entered = threading.Event()
    lane1_release = threading.Event()
    lane1_duration: list[float] = []

    tel1_entered = threading.Event()
    tel1_release = threading.Event()
    tel1_duration: list[float] = []

    lane2_entered = threading.Event()
    lane2_release = threading.Event()
    tel2_entered = threading.Event()
    tel2_release = threading.Event()

    written_seqs: list[int] = []
    written_lock = threading.Lock()

    def _run_hook(hook: dict[str, Any], fd: int) -> None:
        hook["entered"].set()
        t_start = time.monotonic()
        hook["release"].wait(timeout=20.0)
        elapsed = time.monotonic() - t_start
        if hook.get("durations") is not None:
            hook["durations"].append(elapsed)
        real_fsync(fd)

    def _injected_fsync(fd: int) -> None:
        nonlocal pending_lane_hook, pending_writer_hook
        tname = threading.current_thread().name
        hook: dict[str, Any] | None = None
        if tname == "qexp-local-commit-lane":
            with hook_lock:
                if pending_lane_hook is not None:
                    hook = pending_lane_hook
                    pending_lane_hook = None
        elif tname == "qexp-telemetry-writer":
            with hook_lock:
                if pending_writer_hook is not None:
                    hook = pending_writer_hook
                    pending_writer_hook = None
        if hook is not None:
            _run_hook(hook, fd)
            return
        real_fsync(fd)

    def _observing_replace(path: Path, value: Any, **kwargs: Any) -> Any:
        res = real_replace(path, value, **kwargs)
        if path == paths_1.diagnostics_telemetry_file and isinstance(value, Mapping) and "sample_seq" in value:
            with written_lock:
                written_seqs.append(int(value["sample_seq"]))
        return res

    monkeypatch.setattr(os, "fsync", _injected_fsync)
    monkeypatch.setattr(local_lanes_mod, "atomic_replace_json", _observing_replace)

    try:
        epoch_1 = pooled.begin_epoch()

        # Healthy control: pre-seed RESERVED_UNSENT (rev 1) via production admit_new_work() before stall.
        healthy_decision = lane_1.admit_new_work(
            acq_id,
            None,
            op_id=_OP_1,
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_1,
            registry_revision=Revision(5),
            binding_key=bkey_1,
            op=LocalCommitOp.reserve_provisional(_make_reserve_req(acq_id, gpu_id=0), capabilities=_CAPS),
        )
        assert isinstance(healthy_decision, AdmissionDecision)
        assert healthy_decision.admitted is True
        assert healthy_decision.enqueued is True
        assert healthy_decision.suppressed_reason is None
        assert healthy_decision.degraded_state.active is False
        assert lane_submit_calls == 1
        c_reserve = _wait_for_completion(lane_1, timeout_s=5.0)
        assert c_reserve.outcome == "committed"
        assert c_reserve.new_rev == Revision(1)

        # Warm healthy project worker before measuring live stall responsiveness.
        pooled.submit(_make_observe_request("proj-healthy", request_id="req-warm", tx_id="tx-warm"))
        ev_warm = _poll_until_events(pooled, 1, timeout_s=5.0)[0]
        assert ev_warm.effect_status is EffectStatus.PROVEN_NO_EFFECT

        # Arm BOTH real 20.0s fsync stalls concurrently.
        with hook_lock:
            pending_lane_hook = {"entered": lane1_entered, "release": lane1_release, "durations": lane1_duration}
            pending_writer_hook = {"entered": tel1_entered, "release": tel1_release, "durations": tel1_duration}

        assert lane_1.submit(
            acq_id,
            ExpectedRevision(Revision(1)),
            op_id=_OP_2,
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_1,
            registry_revision=Revision(5),
            binding_key=bkey_1,
            tx_id=_TX_1,
            request_id=_REQ_1,
            op=LocalCommitOp.commit_send_gate(
                acq_id,
                ExpectedRevision(Revision(1)),
                capabilities=_CAPS,
                tx_id=_TX_1,
                epoch=epoch_1,
                request_id=_REQ_1,
            ),
        )
        writer_1.publish_coalesced("telemetry", 10, {"sample_seq": 10, "marker": "old-seq-10"})

        assert lane1_entered.wait(timeout=5.0), "LocalCommitLane did not enter real os.fsync"
        assert tel1_entered.wait(timeout=5.0), "TelemetryWriter did not enter real os.fsync"

        # (1) Unrelated healthy project's renewal + observe completes and is consumed in < 1.0s.
        t_obs = time.monotonic()
        pooled.submit(_make_renew_request("proj-healthy", request_id="req-renew-live", tx_id="tx-renew-live"))
        ev_renew = _poll_until_events(pooled, 1, timeout_s=1.0)[0]
        obs_elapsed = time.monotonic() - t_obs
        assert obs_elapsed < 1.0
        assert ev_renew.authority_status is AuthorityStatus.CURRENT
        assert ev_renew.effect_status is EffectStatus.COMMITTED
        assert isinstance(ev_renew.payload, ValidateAndRenewRegistrationResponsePayload)

        # (3) Concurrent reserve_provisional(..., blocking=False) yields BusyLockYield in < 0.05s.
        t_busy = time.monotonic()
        busy = ledger_1.reserve_provisional(
            _make_reserve_req(other_acq_id, gpu_id=1),
            capabilities=_CAPS,
            blocking=False,
        )
        busy_elapsed = time.monotonic() - t_busy
        assert isinstance(busy, BusyLockYield)
        assert busy_elapsed < 0.05

        # (4) Coalesce seq=11 -> seq=12 while seq=10 is blocked, and flip epoch E1 -> E2.
        writer_1.publish_coalesced("telemetry", 11, {"sample_seq": 11, "marker": "coalesced-11"})
        writer_1.publish_coalesced("telemetry", 12, {"sample_seq": 12, "marker": "latest-12"})
        loss_count, loss_channels = writer_1.coverage_loss_snapshot()
        assert loss_count >= 1
        assert "telemetry" in loss_channels

        epoch_2 = pooled.begin_epoch()
        assert epoch_2.value > epoch_1.value

        # (2) Wait until oldest in-flight commit crosses 1.0s and assert production admit_new_work()
        #     suppresses 3 distinct new-admission candidates with zero enqueues onto LocalCommitLane.
        pre_stall_submit_calls = lane_submit_calls
        _wait_for(lambda: lane_1.in_flight_oldest_age() >= 1.0, timeout_s=3.0)
        degraded = lane_1.evaluate_degraded_state(slow_threshold_s=1.0)
        assert degraded.active is True
        assert degraded.reason == agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED)
        assert degraded.stalled_op_id == _OP_2

        reserve_decision = lane_1.admit_new_work(
            suppressed_reserve_acq,
            None,
            op_id=OperationId("op-suppressed-reserve"),
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_2,
            registry_revision=Revision(5),
            binding_key=bkey_1,
            op=LocalCommitOp.reserve_provisional(
                ProvisionalReserveRequest(
                    project_id=ProjectId("proj-suppressed"),
                    shared_root=Path("/mnt/shared/proj-suppressed/.qexp"),
                    machine_name=_MACHINE,
                    binding_generation=_GEN_1,
                    task_id=TaskId("fedcba987654"),
                    group_name=None,
                    lane="gpu",
                    gpu_ids=(1,),
                    cpu_slots=None,
                    admission_role="primary",
                    admitted_as_borrow=False,
                    gpu_limit_gpus=1,
                    group_worker_set_epoch=None,
                    worker_state_epoch=None,
                    expected_registry_revision=Revision(5),
                    acquisition_id=suppressed_reserve_acq,
                ),
                capabilities=_CAPS,
            ),
            slow_threshold_s=1.0,
        )
        gate_decision = lane_1.admit_new_work(
            suppressed_gate_acq,
            ExpectedRevision(Revision(1)),
            op_id=OperationId("op-suppressed-gate"),
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_2,
            registry_revision=Revision(5),
            binding_key=bkey_1,
            tx_id=TxId("tx-suppressed-gate"),
            request_id=RequestId("req-suppressed-gate"),
            op=LocalCommitOp.commit_send_gate(
                suppressed_gate_acq,
                ExpectedRevision(Revision(1)),
                capabilities=_CAPS,
                tx_id=TxId("tx-suppressed-gate"),
                epoch=epoch_2,
                request_id=RequestId("req-suppressed-gate"),
            ),
            slow_threshold_s=1.0,
        )
        from qqtools.plugins.qexp.kernel import HostId, ProcessIdentity
        from qqtools.plugins.qexp.machine import (
            HandoffFenceSnapshot,
            LeaseOwnerIdentity,
            PreemptibleActivateRequest,
            PreemptibleSendResult,
        )

        scope = os_env.current_process_scope()
        owner_obs = os_env.observe_exact_process(os.getpid(), 0, expected_boot_id=scope.boot_id)
        assert owner_obs.stat is not None
        owner = LeaseOwnerIdentity(
            host_id=scope.host_id,
            boot_id=BootId(scope.boot_id),
            pid_ns=scope.pid_ns_inode,
            pid=os.getpid(),
            start_ticks=owner_obs.stat.start_time_ticks,
        )
        idle_act_req = PreemptibleActivateRequest(
            idle_instance_id=suppressed_idle_id,
            owner_instance_id=_INSTANCE_ID,
            runtime_id=runtime_id_1,
            runtime_generation=1,
            expected_record_rev=ExpectedRevision(Revision(2)),
            owner_identity=owner,
            process_identity=ProcessIdentity(
                host_id=HostId(owner.host_id),
                boot_id=owner.boot_id,
                pid_ns=owner.pid_ns,
                wrapper_pid=None,
                wrapper_start_ticks=None,
                process_group_id=4242,
                process_group_start_ticks=99,
            ),
            resolved_gpu_ids=(1,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=_DIGEST,
            handoff_membership_rev=0,
            config_digest=_DIGEST,
            expires_mono=time.monotonic() + 60.0,
            expected_demand_revision=Revision(1),
        )
        idle_decision = lane_1.admit_new_work(
            IdleCommitKey(suppressed_idle_id),
            None,
            op_id=OperationId("op-suppressed-idle"),
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_2,
            registry_revision=Revision(5),
            binding_key=None,
            op=LocalCommitOp.activate_preemptible_lease_and_send(
                idle_act_req,
                capabilities=_CAPS,
                handoff_check=lambda: HandoffFenceSnapshot(membership_rev=0, pending_count=0),
                send_go=lambda: PreemptibleSendResult("definitely_unsent", "suppressed"),
            ),
            slow_threshold_s=1.0,
        )
        expected_reason = agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED)
        for decision in (reserve_decision, gate_decision, idle_decision):
            assert decision.admitted is False
            assert decision.enqueued is False
            assert decision.suppressed_reason == expected_reason
            assert decision.degraded_state.active is True
            assert decision.degraded_state.reason == expected_reason
            assert decision.degraded_state.stalled_op_id == _OP_2
        assert lane_submit_calls == pre_stall_submit_calls

        # (5) Verify < 1.0s bounded shutdown responsiveness on a second stalled pair concurrently
        #     inside the same 20s window (so wall time remains ~20s, without aborting pair 1).
        lane_2 = LocalCommitLane(ledger_2, slow_threshold_s=1.0)
        writer_2 = TelemetryWriter(paths_2)
        with hook_lock:
            pending_lane_hook = {"entered": lane2_entered, "release": lane2_release, "durations": None}
            pending_writer_hook = {"entered": tel2_entered, "release": tel2_release, "durations": None}
        assert lane_2.submit(
            AcquisitionId("acq-shut-2"),
            None,
            op_id=OperationId("op-shut-2"),
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_2,
            registry_revision=Revision(5),
            binding_key=bkey_2,
            op=LocalCommitOp.reserve_provisional(
                _make_reserve_req(AcquisitionId("acq-shut-2"), gpu_id=0),
                capabilities=_CAPS,
            ),
        )
        writer_2.publish_coalesced("telemetry", 1, {"sample_seq": 1, "marker": "shut-block"})
        assert lane2_entered.wait(timeout=5.0)
        assert tel2_entered.wait(timeout=5.0)

        t_stop_lane = time.monotonic()
        assert lane_2.stop(join_timeout_s=0.3) is False
        stop_lane_elapsed = time.monotonic() - t_stop_lane
        assert stop_lane_elapsed < 0.6

        t_close_writer = time.monotonic()
        assert writer_2.close(timeout_s=0.2) is False
        close_writer_elapsed = time.monotonic() - t_close_writer
        assert close_writer_elapsed < 0.6
        assert (stop_lane_elapsed + close_writer_elapsed) < 1.0

        lane2_release.set()
        tel2_release.set()

        # (6) Wait naturally for BOTH real 20.0s fsync blocks to finish (never releasing early).
        late_completion = _wait_for_completion(lane_1, timeout_s=25.0)
        assert late_completion.outcome == "committed"
        assert late_completion.new_rev == Revision(2)
        assert late_completion.executor_epoch == epoch_1
        _wait_for(lambda: 12 in written_seqs, timeout_s=5.0)

        assert lane1_duration and lane1_duration[0] >= 19.5
        assert tel1_duration and tel1_duration[0] >= 19.5

        # Feed late SendGateTicket(epoch=E1) against AuthoritySnapshot(epoch=E2).
        late_ticket = SendGateTicket(
            acquisition_id=acq_id,
            committed_rev=late_completion.new_rev,
            tx_id=_TX_1,
            request_id=_REQ_1,
            executor_epoch=late_completion.executor_epoch,
            registry_revision=late_completion.registry_revision,
            binding_key=bkey_1,
            op_id=late_completion.op_id,
            owner_instance_id=late_completion.owner_instance_id,
        )
        authority_e2 = AuthoritySnapshot(
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_2,
            registry_revision=Revision(5),
            binding_key=bkey_1,
            binding_enabled=True,
        )
        claim_request = PortRequest(
            request_id=_REQ_1,
            tx_id=_TX_1,
            operation_kind=OperationKind.COMMIT_CLAIM,
            binding_key=bkey_1,
            canonical_shared_root=str(_SHARED_PLACEHOLDER),
            registry_revision=Revision(5),
            delegator_principal=PrincipalKind.LIVE_AGENT,
            actor_capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
            binding_enabled=True,
            source_revisions=MappingProxyType({}),
            payload=CommitClaimRequestPayload(
                task_id=_TASK_ID,
                acquisition_id=acq_id,
                machine_name=_MACHINE,
                lane="gpu",
                expected_task_rev=ExpectedRevision(Revision(1)),
                claim_digest=_DIGEST,
                gpu_ids=(0,),
            ),
        )
        decision = CommitSendGate().verify_and_admit(late_ticket, authority_e2, claim_request)
        assert isinstance(decision, StaleGateCompletion)
        assert decision.must_reconcile_tx is True

        # Zero bytes sent to worker socket and zero new-epoch capacity released.
        with pytest.raises(ContractViolationError) as exc_stale:
            pooled.submit(claim_request, gate_token=decision)  # type: ignore[arg-type]
        assert exc_stale.value.reason == IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref()
        logged_reqs = req_log.read_text(encoding="utf-8") if req_log.exists() else ""
        assert _REQ_1.value not in logged_reqs

        persisted_resp = ledger_1.get_responsibility(acq_id)
        assert persisted_resp is not None
        assert persisted_resp.rev == 2
        assert persisted_resp.state is LocalResponsibilityState.MAY_HAVE_SENT
        assert persisted_resp.capacity_held is True
        assert ledger_1.snapshot_occupancy().held_gpu_ids == frozenset({0})

        # Confirm zero delayed execution of suppressed admissions after recovery.
        assert lane_1.drain_completions() == ()
        assert lane_submit_calls == pre_stall_submit_calls
        assert ledger_1.get_responsibility(suppressed_reserve_acq) is None
        assert ledger_1.get_responsibility(suppressed_gate_acq) is None
        resp_files = sorted(p.name for p in paths_1.responsibilities_dir.iterdir() if p.suffix == ".json")
        assert resp_files == [paths_1.responsibility_file(acq_id).name]
        obs = ledger_1.observe_preemptible_lease_readonly()
        assert obs.present and obs.valid and obs.slot is not None and obs.slot.lease is None

        # Healthy control after recovery: production admit_new_work() re-opens and commits normally.
        recovered_decision = lane_1.admit_new_work(
            recovered_acq,
            None,
            op_id=OperationId("op-recovered-after-stall"),
            owner_instance_id=_INSTANCE_ID,
            executor_epoch=epoch_2,
            registry_revision=Revision(5),
            binding_key=bkey_1,
            op=LocalCommitOp.reserve_provisional(
                ProvisionalReserveRequest(
                    project_id=ProjectId("proj-recovered"),
                    shared_root=Path("/mnt/shared/proj-recovered/.qexp"),
                    machine_name=_MACHINE,
                    binding_generation=_GEN_1,
                    task_id=TaskId("abcdef123456"),
                    group_name=None,
                    lane="gpu",
                    gpu_ids=(1,),
                    cpu_slots=None,
                    admission_role="primary",
                    admitted_as_borrow=False,
                    gpu_limit_gpus=1,
                    group_worker_set_epoch=None,
                    worker_state_epoch=None,
                    expected_registry_revision=Revision(5),
                    acquisition_id=recovered_acq,
                ),
                capabilities=_CAPS,
            ),
            slow_threshold_s=1.0,
        )
        assert recovered_decision.admitted is True
        assert recovered_decision.enqueued is True
        assert recovered_decision.suppressed_reason is None
        assert recovered_decision.degraded_state.active is False
        assert lane_submit_calls == pre_stall_submit_calls + 1
        c_recovered = _wait_for_completion(lane_1, timeout_s=5.0)
        assert c_recovered.outcome == "committed"
        assert c_recovered.new_rev == Revision(1)

        # TelemetryWriter coalesced seq=11, wrote seq=12, and rejects stale seq=10 afterward.
        assert 11 not in written_seqs
        assert written_seqs == [10, 12]
        writer_1.publish_coalesced("telemetry", 10, {"sample_seq": 10, "marker": "stale-replay-10"})
        time.sleep(0.05)
        on_disk = read_json_limited(
            paths_1.diagnostics_telemetry_file,
            max_bytes=TELEMETRY_MAX_BYTES,
            record_type="agent_telemetry",
        )
        assert on_disk["sample_seq"] == 12
        assert on_disk["marker"] == "latest-12"
        assert written_seqs == [10, 12]
    finally:
        lane1_release.set()
        tel1_release.set()
        lane2_release.set()
        tel2_release.set()
        pooled.close()
        lane_1.stop(join_timeout_s=2.0)
        writer_1.close(timeout_s=2.0)
        if lane_2 is not None:
            lane_2.stop(join_timeout_s=2.0)
        if writer_2 is not None:
            writer_2.close(timeout_s=2.0)


# ---------------------------------------------------------------------------
# Redline #4: Dual-Gate Zero-Nested Launch, PR_SET_PDEATHSIG & python -I
# ---------------------------------------------------------------------------


def _is_process_alive_non_zombie(pid: int) -> bool:
    obs = os_env.observe_process_identity(pid)
    return obs.state == "present" and obs.stat is not None and obs.stat.state_char != "Z"


def test_redline4_runner_guardian_dual_gate_pdeathsig_and_python_I_isolation(tmp_path: Path) -> None:
    """Prove runner->guardian->child+grandchild lifecycle, PDEATHSIG target, and zero machine import."""
    # Part A: Kill mock-Agent parent -> runner, guardian, and child survive and write exit.json.
    survive_root = tmp_path / "survive"
    survive_root.mkdir()
    consume_marker_a = survive_root / "consume_lock_empty.json"
    release_marker = survive_root / "release.flag"
    child_done = survive_root / "child_done.txt"

    child_survive_code = (
        "import os, sys, time; "
        "from pathlib import Path; "
        "release = Path(sys.argv[1]); done = Path(sys.argv[2]); "
        "deadline = time.monotonic() + 15.0\n"
        "while not release.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "assert release.exists(), 'release marker never appeared'\n"
        "done.write_text(str(os.getpid()), encoding='utf-8')\n"
    )
    runner_script = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import (
    ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,
    LaunchId, MachineName, Nonce, ProjectId, RuntimeId, TaskId,
)
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

src_root = sys.argv[1]
machine_root = Path(sys.argv[2])
consume_marker = Path(sys.argv[3])
cmd_args = tuple(sys.argv[4:])

task_id = TaskId("0123456789ab")
seed = RunnerClaimantSeed(
    runtime_id=RuntimeId("a" * 64),
    project_id=ProjectId("proj-alpha"),
    binding_gen=Incarnation("inc-1"),
    acquisition_id=AcquisitionId("acq-1"),
    task_id=task_id,
    attempt_id=AttemptId(task_id, 1),
    attempt_number=1,
    fencing_token=FencingToken(7),
    launch_id=LaunchId("b" * 32),
)
payload = LaunchExecutionPayload(
    project_id=seed.project_id,
    task_id=seed.task_id,
    attempt_id=seed.attempt_id,
    attempt_number=seed.attempt_number,
    acquisition_id=seed.acquisition_id,
    fencing_token=seed.fencing_token,
    launch_id=seed.launch_id,
    machine_name=MachineName("gpu-node-1"),
    group_name=None,
    command=(sys.executable, "-c", *cmd_args),
    working_directory=str(machine_root),
    assigned_gpus=(),
    is_cpu_only=True,
    submission_op_id=None,
    shared_log_path=machine_root / "logs" / "attempt.log",
)

class Port:
    def consume_launch(self, claimant):
        assert_lock_stack_empty()
        consume_marker.write_text(json.dumps({"lock_stack_empty": True}), encoding="utf-8")
        return ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof={"cell_incarnation": "c1", "rev": 1, "tx_id": "t1", "commit_nonce": "1" * 32},
        )
    def load_task_env(self, task_id, op_id):
        return None
    def prepare_progress_env(self, payload, *, wrapper_start_ticks):
        return None

def builder(command, expected_runner_pid, fail_closed_reason):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        "raise SystemExit(run_guardian(sys.argv[3:], expected_runner_pid=int(sys.argv[2])))"
    )
    return (sys.executable, "-I", "-c", code, src_root, str(expected_runner_pid), *command)

run_attempt(
    machine_root=machine_root,
    seed=seed,
    gate_port=Port(),
    runner_nonce=Nonce("c" * 32),
    guardian_command_builder=builder,
)
"""
    mock_agent_script = """
import subprocess, sys, time
subprocess.Popen(
    [sys.executable, "-I", "-c", sys.argv[1], *sys.argv[2:]],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
time.sleep(60)
"""
    agent_proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            mock_agent_script,
            runner_script,
            str(SRC_ROOT),
            str(survive_root),
            str(consume_marker_a),
            child_survive_code,
            str(release_marker),
            str(child_done),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    reg_a = None
    try:
        _wait_for(
            lambda: read_registration(survive_root, ProjectId("proj-alpha"), _ATTEMPT_ID) is not None, timeout_s=10.0
        )
        reg_a = read_registration(survive_root, ProjectId("proj-alpha"), _ATTEMPT_ID)
        assert reg_a is not None
        assert json.loads(_wait_for_file(consume_marker_a)) == {"lock_stack_empty": True}

        os.kill(agent_proc.pid, signal.SIGKILL)
        agent_proc.wait(timeout=5.0)
        time.sleep(0.3)

        assert reg_a.process_identity.wrapper_pid is not None
        assert reg_a.process_identity.wrapper_start_ticks is not None
        runner_probe = probe_wrapper_process(
            host_id=reg_a.process_identity.host_id,
            boot_id=reg_a.process_identity.boot_id,
            pid_ns=reg_a.process_identity.pid_ns,
            pid=reg_a.process_identity.wrapper_pid,
            start_ticks=reg_a.process_identity.wrapper_start_ticks,
        )
        assert runner_probe.verdict is ProbeVerdict.ALIVE
        assert probe_process_group(reg_a.process_identity).verdict is ProbeVerdict.ALIVE

        release_marker.write_text("go", encoding="utf-8")
        _wait_for(lambda: read_exit(survive_root, ProjectId("proj-alpha"), _ATTEMPT_ID) is not None, timeout_s=10.0)
        exit_rec = read_exit(survive_root, ProjectId("proj-alpha"), _ATTEMPT_ID)
        assert exit_rec is not None
        assert exit_rec.observed_exit_code == 0
        assert exit_rec.signal is None
        assert child_done.is_file()
    finally:
        release_marker.write_text("go", encoding="utf-8")
        if agent_proc.poll() is None:
            agent_proc.kill()
            agent_proc.wait(timeout=5.0)
        if reg_a is not None:
            try:
                os.killpg(reg_a.process_identity.process_group_id, signal.SIGKILL)
            except OSError:
                pass

    # Part B: SIGKILL runner -> guardian PR_SET_PDEATHSIG(SIGUSR1) kills child + grandchild group < 2s.
    kill_root = tmp_path / "pdeathsig"
    kill_root.mkdir()
    consume_marker_b = kill_root / "consume_lock_empty.json"
    ready_file = kill_root / "tree_ready.json"
    grandchild_code = "import time; time.sleep(60)"
    child_tree_code = (
        "import json, os, subprocess, sys, time; "
        "from pathlib import Path; "
        "gc = subprocess.Popen([sys.executable, '-c', sys.argv[2]]); "
        "Path(sys.argv[1]).write_text(json.dumps({"
        "'child_pid': os.getpid(), 'grandchild_pid': gc.pid, 'pgid': os.getpgrp()"
        "}), encoding='utf-8'); "
        "time.sleep(60)"
    )
    runner_proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            runner_script,
            str(SRC_ROOT),
            str(kill_root),
            str(consume_marker_b),
            child_tree_code,
            str(ready_file),
            grandchild_code,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    info: dict[str, int] | None = None
    try:
        info = json.loads(_wait_for_file(ready_file, timeout_s=10.0))
        child_pid = int(info["child_pid"])
        grandchild_pid = int(info["grandchild_pid"])
        pgid = int(info["pgid"])
        assert json.loads(_wait_for_file(consume_marker_b)) == {"lock_stack_empty": True}

        _wait_for(lambda: read_registration(kill_root, ProjectId("proj-alpha"), _ATTEMPT_ID) is not None, timeout_s=5.0)
        reg_b = read_registration(kill_root, ProjectId("proj-alpha"), _ATTEMPT_ID)
        assert reg_b is not None
        assert reg_b.process_identity.process_group_id == pgid
        assert probe_process_group(reg_b.process_identity).verdict is ProbeVerdict.ALIVE

        t_kill = time.monotonic()
        os.kill(runner_proc.pid, signal.SIGKILL)
        runner_proc.wait(timeout=5.0)

        kill_deadline = t_kill + 2.0
        while time.monotonic() < kill_deadline:
            grp_verdict = probe_process_group(reg_b.process_identity).verdict
            child_alive = _is_process_alive_non_zombie(child_pid)
            grandchild_alive = _is_process_alive_non_zombie(grandchild_pid)
            if grp_verdict is ProbeVerdict.ABSENT and not child_alive and not grandchild_alive:
                break
            time.sleep(0.02)
        else:
            pytest.fail(
                f"guardian process group {pgid} survived runner SIGKILL beyond 2s "
                f"(verdict={probe_process_group(reg_b.process_identity)}, "
                f"child_alive={_is_process_alive_non_zombie(child_pid)}, "
                f"grandchild_alive={_is_process_alive_non_zombie(grandchild_pid)})"
            )
    finally:
        if runner_proc.poll() is None:
            runner_proc.kill()
            runner_proc.wait(timeout=5.0)
        if info is not None:
            try:
                os.killpg(int(info["pgid"]), signal.SIGKILL)
            except OSError:
                pass

    # Part B2: Blocked SIGUSR1 mask in runner + default guardian_command_builder=None ->
    # guardian unblocks SIGUSR1 before PR_SET_PDEATHSIG and still kills child + grandchild < 2s.
    masked_root = tmp_path / "pdeathsig-masked-default"
    masked_root.mkdir()
    consume_marker_m = masked_root / "consume_lock_empty.json"
    ready_file_m = masked_root / "tree_ready.json"
    masked_runner_script = """
import json, signal, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import (
    ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,
    LaunchId, MachineName, Nonce, ProjectId, RuntimeId, TaskId,
)
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

machine_root = Path(sys.argv[2])
consume_marker = Path(sys.argv[3])
cmd_args = tuple(sys.argv[4:])

task_id = TaskId("0123456789ab")
seed = RunnerClaimantSeed(
    runtime_id=RuntimeId("a" * 64),
    project_id=ProjectId("proj-alpha"),
    binding_gen=Incarnation("inc-1"),
    acquisition_id=AcquisitionId("acq-1"),
    task_id=task_id,
    attempt_id=AttemptId(task_id, 1),
    attempt_number=1,
    fencing_token=FencingToken(7),
    launch_id=LaunchId("b" * 32),
)
payload = LaunchExecutionPayload(
    project_id=seed.project_id,
    task_id=seed.task_id,
    attempt_id=seed.attempt_id,
    attempt_number=seed.attempt_number,
    acquisition_id=seed.acquisition_id,
    fencing_token=seed.fencing_token,
    launch_id=seed.launch_id,
    machine_name=MachineName("gpu-node-1"),
    group_name=None,
    command=(sys.executable, "-c", *cmd_args),
    working_directory=str(machine_root),
    assigned_gpus=(),
    is_cpu_only=True,
    submission_op_id=None,
    shared_log_path=machine_root / "logs" / "attempt.log",
)

class Port:
    def consume_launch(self, claimant):
        assert_lock_stack_empty()
        consume_marker.write_text(json.dumps({"lock_stack_empty": True}), encoding="utf-8")
        return ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof={"cell_incarnation": "c1", "rev": 1, "tx_id": "t1", "commit_nonce": "1" * 32},
        )
    def load_task_env(self, task_id, op_id):
        return None
    def prepare_progress_env(self, payload, *, wrapper_start_ticks):
        return None

run_attempt(
    machine_root=machine_root,
    seed=seed,
    gate_port=Port(),
    runner_nonce=Nonce("c" * 32),
    guardian_command_builder=None,
)
"""
    masked_runner_proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            masked_runner_script,
            str(SRC_ROOT),
            str(masked_root),
            str(consume_marker_m),
            child_tree_code,
            str(ready_file_m),
            grandchild_code,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    info_m: dict[str, int] | None = None
    try:
        info_m = json.loads(_wait_for_file(ready_file_m, timeout_s=10.0))
        child_pid_m = int(info_m["child_pid"])
        grandchild_pid_m = int(info_m["grandchild_pid"])
        pgid_m = int(info_m["pgid"])
        assert json.loads(_wait_for_file(consume_marker_m)) == {"lock_stack_empty": True}

        _wait_for(
            lambda: read_registration(masked_root, ProjectId("proj-alpha"), _ATTEMPT_ID) is not None, timeout_s=5.0
        )
        reg_m = read_registration(masked_root, ProjectId("proj-alpha"), _ATTEMPT_ID)
        assert reg_m is not None
        assert reg_m.process_identity.process_group_id == pgid_m
        assert probe_process_group(reg_m.process_identity).verdict is ProbeVerdict.ALIVE

        t_kill_m = time.monotonic()
        os.kill(masked_runner_proc.pid, signal.SIGKILL)
        masked_runner_proc.wait(timeout=5.0)

        kill_deadline_m = t_kill_m + 2.0
        while time.monotonic() < kill_deadline_m:
            grp_verdict_m = probe_process_group(reg_m.process_identity).verdict
            child_alive_m = _is_process_alive_non_zombie(child_pid_m)
            grandchild_alive_m = _is_process_alive_non_zombie(grandchild_pid_m)
            if grp_verdict_m is ProbeVerdict.ABSENT and not child_alive_m and not grandchild_alive_m:
                break
            time.sleep(0.02)
        else:
            pytest.fail(
                f"guardian process group {pgid_m} survived masked runner SIGKILL beyond 2s "
                f"(verdict={probe_process_group(reg_m.process_identity)}, "
                f"child_alive={_is_process_alive_non_zombie(child_pid_m)}, "
                f"grandchild_alive={_is_process_alive_non_zombie(grandchild_pid_m)})"
            )
    finally:
        if masked_runner_proc.poll() is None:
            masked_runner_proc.kill()
            masked_runner_proc.wait(timeout=5.0)
        if info_m is not None:
            try:
                os.killpg(int(info_m["pgid"]), signal.SIGKILL)
            except OSError:
                pass

    # Part C: Fresh python -I importing execution.runner, execution.guardian, agent.telemetry loads ZERO machine.
    iso_check = """
import sys
sys.path.insert(0, sys.argv[1])
import qqtools.plugins.qexp.execution.runner
import qqtools.plugins.qexp.execution.guardian
import qqtools.plugins.qexp.agent.telemetry

forbidden_prefixes = (
    "qqtools.plugins.qexp.machine",
    "qqtools.plugins.qexp.project",
    "qqtools.plugins.qexp.isolation",
    "qqtools.plugins.qexp.projections",
    "qqtools.plugins.qexp.app",
    "qqtools.plugins.qexp.agent.state",
    "qqtools.plugins.qexp.agent.local_lanes",
    "qqtools.plugins.qexp_v2",
)
loaded_bad = sorted(
    name
    for name in sys.modules
    if any(
        name == prefix or name.startswith(prefix + ".")
        for prefix in forbidden_prefixes
    )
)
assert loaded_bad == [], f"forbidden modules loaded: {loaded_bad}"
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", iso_check, str(SRC_ROOT)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"


# ---------------------------------------------------------------------------
# Wave 0 Deferral Closure: ST-07 (Codec Parity) & ST-09 (Symlinked Shared Root)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _St07Nested:
    ratio: float
    flag: bool


@dataclass(frozen=True, slots=True)
class _St07ParityRecord:
    task_id: TaskId
    digest: Digest
    count: Annotated[int, IntRange(min_value=-10, max_value=100)]
    label: Annotated[str, StrRule(min_len=1, max_len=32)]
    items: Annotated[tuple[int, ...], TupleRule(min_len=0, max_len=8)]
    meta: Annotated[Mapping[str, int], MappingRule(min_len=0, max_len=8, key_rule=StrRule(min_len=1, max_len=8))]
    nested: _St07Nested


def test_wave0_closure_st07_codec_parity_and_st09_registry_symlink_rejection(tmp_path: Path) -> None:
    """Close ST-07 (SchemaCodec vs StrictJsonCodec(max_depth=16)) and ST-09 (symlinked shared_root)."""
    # ST-07: bit-level canonical parity and matching rejection semantics.
    strict_codec = StrictJsonCodec(max_depth=16)
    schema_codec = SchemaCodec()
    assert isinstance(schema_codec.strict_json, StrictJsonCodec)

    record = _St07ParityRecord(
        task_id=_TASK_ID,
        digest=_DIGEST,
        count=42,
        label="g15-parity-α",
        items=(3, 1, 4),
        meta=MappingProxyType({"z_key": 2, "a_key": 1}),
        nested=_St07Nested(ratio=1.25, flag=True),
    )
    plain = {
        "task_id": _TASK_ID.value,
        "digest": _DIGEST.value,
        "count": 42,
        "label": "g15-parity-α",
        "items": [3, 1, 4],
        "meta": {"z_key": 2, "a_key": 1},
        "nested": {"ratio": 1.25, "flag": True},
    }

    encoded_schema = schema_codec.encode_bytes(_St07ParityRecord, record, max_bytes=4096)
    encoded_strict = strict_codec.encode_canonical_bytes(plain, max_bytes=4096, record_type="_St07ParityRecord")
    assert encoded_schema == encoded_strict
    assert schema_codec.canonical_digest(_St07ParityRecord, record, max_bytes=4096).value == canonical_json_digest(
        plain
    )
    assert schema_codec.decode_bytes(_St07ParityRecord, encoded_schema, max_bytes=4096) == record

    # Duplicate keys, NaN, Inf, -Inf, depth-17, and oversize all rejected equivalently.
    bad_cases = (
        (b'{"a":1,"a":2}', "duplicate_key", CodecDuplicateKeyError),
        (b'{"x":NaN}', "non_finite_number", CodecValueError),
        (b'{"x":Infinity}', "non_finite_number", CodecValueError),
        (b'{"x":-Infinity}', "non_finite_number", CodecValueError),
        ((b'{"a":' * 17) + b"1" + (b"}" * 17), "max_depth_exceeded", CodecDepthError),
    )
    for raw, strict_reason, schema_exc in bad_cases:
        with pytest.raises(StrictJsonError) as strict_err:
            strict_codec.decode_bytes(raw, max_bytes=4096, record_type="st07")
        assert strict_err.value.reason == strict_reason
        with pytest.raises(schema_exc):
            schema_codec.decode_bytes(_St07ParityRecord, raw, max_bytes=4096)

    oversize_limit = len(encoded_schema) - 1
    with pytest.raises(RecordSizeError):
        strict_codec.encode_canonical_bytes(plain, max_bytes=oversize_limit, record_type="st07")
    with pytest.raises(CodecSizeError):
        schema_codec.encode_bytes(_St07ParityRecord, record, max_bytes=oversize_limit)

    # ST-09: real ProjectRegistry.upsert_binding rejects leaf and intermediate symlinked shared roots.
    paths = MachinePaths.resolve(tmp_path / "machine-st09", allow_volatile_for_test=True)
    from qqtools.plugins.qexp.machine import MachineIdentity

    ident = MachineIdentity(paths).load_or_initialize()
    registry = ProjectRegistry(paths)

    real_parent = tmp_path / "real-parent"
    real_qexp = real_parent / "proj" / ".qexp"
    real_qexp.mkdir(parents=True)

    leaf_dir = tmp_path / "leaf-proj"
    leaf_dir.mkdir()
    leaf_symlink = leaf_dir / ".qexp"
    leaf_symlink.symlink_to(real_qexp)

    parent_symlink = tmp_path / "link-parent"
    parent_symlink.symlink_to(real_parent)
    intermediate_symlink = parent_symlink / "proj" / ".qexp"

    def _binding_for(shared_root: Path) -> ProjectBinding:
        return ProjectBinding(
            project_id=ProjectId("proj-st09"),
            shared_root=os.fspath(shared_root),
            machine_name=_MACHINE,
            enabled=True,
            binding_generation=_GEN_1,
            runtime_id=ident.runtime_id,
            runtime_root=os.fspath(paths.root),
        )

    for bad_root in (leaf_symlink, intermediate_symlink):
        with pytest.raises(RegistryError) as exc_info:
            registry.upsert_binding(_binding_for(bad_root))
        assert exc_info.value.reason == MachineReasonCode.UNCANONICAL_SHARED_ROOT.to_reason_ref()

    snap = registry.upsert_binding(_binding_for(real_qexp))
    assert isinstance(snap, RegistrySnapshot)
    assert snap.revision == Revision(1)
    assert snap.bindings[0].shared_root == os.fspath(real_qexp)
    assert paths.projects_registry_file.exists()
    assert not (paths.root / "inventory.json").exists()
