"""Integration tests for ``qexp_v2.isolation.{sandbox, worker}``.

Exercises real Linux subprocesses running ``WorkerRuntime.serve_pool`` and
``WorkerRuntime.serve_oneshot`` over ``socketpair(AF_UNIX, SOCK_STREAM)`` with real
``SlotLeasePool`` ``pass_fds`` inheritance, without ``setuptools`` or ``rich``.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import struct
import subprocess
import sys
import textwrap
import time
import zlib
from dataclasses import replace
from pathlib import Path

import pytest

from qqtools.plugins.qexp.isolation.codec import (
    FRAME_FLAG_RESPONSE,
    FRAME_FLAG_WORKER_RETIRING,
    FRAME_HEADER_FORMAT,
    FRAME_MAGIC,
    PROTOCOL_VERSION,
    SchemaCodec,
)
from qqtools.plugins.qexp.isolation.contracts import (
    OPERATION_CONTRACTS,
    BindingKey,
    CommitClaimRequestPayload,
    CommitClaimResponsePayload,
    IsolationReasonCode,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    RequestEnvelope,
    ResponseEnvelope,
)
from qqtools.plugins.qexp.isolation.sandbox import (
    EpochFenceStore,
    SlotLockTable,
    SlotOwnerTag,
    SlotState,
    WorkerSandbox,
    decode_slot_tag,
    encode_slot_tag,
)
from qqtools.plugins.qexp.isolation.worker import HandlerRegistry, HandlerResult
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    HostId,
    Incarnation,
    InstanceId,
    MachineName,
    PrincipalKind,
    ProjectId,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
)
from qqtools.plugins.qexp.storage.os_env import current_process_scope, observe_process_identity

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_RUNTIME_ID = RuntimeId("a" * 64)
_INSTANCE_ID = InstanceId("b" * 32)
_PROJECT_ID = ProjectId("proj-iso")
_BINDING_GEN = Incarnation("gen-1")
_BINDING_KEY = BindingKey(runtime_id=_RUNTIME_ID, project_id=_PROJECT_ID, binding_gen=_BINDING_GEN)
_DIGEST = Digest("c" * 64)
_MACHINE = MachineName("m1")
_TASK_ID_RAW = "0123456789ab"


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    return env


def _wait_for(predicate, *, timeout_s: float = 5.0, interval_s: float = 0.01) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    raise AssertionError(f"condition did not become true within {timeout_s}s")


def _poll_until_event(sandbox: WorkerSandbox, *, timeout_s: float = 5.0):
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


def _make_observe_envelope(
    *,
    epoch: int = 1,
    request_id: str = "req-obs-1",
    tx_id: str = "tx-obs-1",
    reg_rev: int = 1,
) -> RequestEnvelope[ObserveScopeStateRequestPayload]:
    return RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(epoch),
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=_BINDING_KEY,
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(reg_rev),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions={},
        deadline_mono=time.monotonic() + 2.0,
        payload=ObserveScopeStateRequestPayload(scope_kind="quiescence"),
    )


def _make_claim_envelope(
    *,
    epoch: int = 1,
    request_id: str = "req-claim-1",
    tx_id: str = "tx-claim-1",
    shared_root: str = "/tmp/shared",
) -> RequestEnvelope[CommitClaimRequestPayload]:
    return RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(epoch),
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.COMMIT_CLAIM,
        binding_key=_BINDING_KEY,
        canonical_shared_root=shared_root,
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions={},
        deadline_mono=time.monotonic() + 2.0,
        payload=CommitClaimRequestPayload(
            task_id=TaskId(_TASK_ID_RAW),
            acquisition_id=AcquisitionId("acq-1"),
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(Revision(0)),
            claim_digest=_DIGEST,
            gpu_ids=(0,),
            cpu_count=1,
        ),
    )


def _pack_frame(flags: int, payload: bytes) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(FRAME_HEADER_FORMAT, FRAME_MAGIC, PROTOCOL_VERSION, flags, len(payload), crc)
    return header + payload


def _write_worker_script(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / name
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return script


def _script_command_builder(script: Path, *extra_args: str):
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


_NORMAL_WORKER_BODY = """
    import os, socket, sys
    from pathlib import Path
    from qqtools.plugins.qexp.isolation.contracts import (
        CommitClaimResponsePayload,
        ObserveScopeStateResponsePayload,
        OperationKind,
    )
    from qqtools.plugins.qexp.isolation.sandbox import EpochFenceStore
    from qqtools.plugins.qexp.isolation.worker import (
        BindingAuthorityFenced,
        HandlerRegistry,
        HandlerResult,
        WorkerRuntime,
    )
    from qqtools.plugins.qexp.kernel import (
        EffectStatus,
        Epoch,
        ProofVerdict,
        TxDecisionStatus,
    )
    from qqtools.plugins.qexp.storage.store import atomic_replace_json, fenced_mutations

    runtime_root = Path(sys.argv[1])
    channel_fd = int(sys.argv[2])
    slot_fd = int(sys.argv[3])
    slot_index = int(sys.argv[4])
    scenario = sys.argv[5] if len(sys.argv) > 5 else "normal"

    def noop(env, actor, fence, budget):
        return HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT)

    def handle_observe(env, actor, fence, budget):
        return HandlerResult(
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(
                scope_kind=env.payload.scope_kind,
                verdict=ProofVerdict.VERIFIED,
                quiescent=True,
            ),
        )

    class Guard:
        def __init__(self, fail_now: bool = False):
            self.fail_now = fail_now
        def verify_before_write(self, envelope):
            if self.fail_now:
                raise BindingAuthorityFenced("guard rejected binding")

    guard = None
    if scenario == "pre_write_guard_fence":
        guard = Guard(fail_now=True)
    elif scenario == "post_write_guard_fence":
        guard = Guard(fail_now=False)

    def handle_claim(env, actor, fence, budget):
        shared_root = Path(env.canonical_shared_root)
        target = shared_root / "claim-marker.json"
        if scenario == "pre_write_epoch_fence":
            EpochFenceStore(runtime_root).publish(Epoch(env.executor_epoch.value + 1), active=True)
            with fenced_mutations(fence.mutation_fence(shared_root)):
                atomic_replace_json(target, {"step": 1}, max_bytes=1024)
        elif scenario == "post_write_epoch_fence":
            with fenced_mutations(fence.mutation_fence(shared_root)):
                atomic_replace_json(target, {"step": 1}, max_bytes=1024)
                EpochFenceStore(runtime_root).publish(Epoch(env.executor_epoch.value + 1), active=True)
                atomic_replace_json(target, {"step": 2}, max_bytes=1024)
        elif scenario == "post_write_exception":
            with fenced_mutations(fence.mutation_fence(shared_root)):
                atomic_replace_json(target, {"step": 1}, max_bytes=1024)
            raise RuntimeError("boom after write")
        elif scenario == "post_commit_epoch_flip":
            with fenced_mutations(fence.mutation_fence(shared_root)):
                atomic_replace_json(target, {"step": 1}, max_bytes=1024)
            EpochFenceStore(runtime_root).publish(Epoch(env.executor_epoch.value + 1), active=True)
        elif scenario == "pre_write_guard_fence":
            with fenced_mutations(fence.mutation_fence(shared_root)):
                atomic_replace_json(target, {"step": 1}, max_bytes=1024)
        elif scenario == "post_write_guard_fence":
            with fenced_mutations(fence.mutation_fence(shared_root)):
                atomic_replace_json(target, {"step": 1}, max_bytes=1024)
                guard.fail_now = True
                atomic_replace_json(target, {"step": 2}, max_bytes=1024)
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=CommitClaimResponsePayload(
                task_id=env.payload.task_id,
                acquisition_id=env.payload.acquisition_id,
                decision=TxDecisionStatus.COMMITTED,
            ),
        )

    reg = HandlerRegistry()
    for kind in OperationKind:
        if kind is OperationKind.OBSERVE_SCOPE_STATE:
            reg.register(kind, handle_observe)
        elif kind is OperationKind.COMMIT_CLAIM:
            reg.register(kind, handle_claim)
        else:
            reg.register(kind, noop)
    frozen = reg.freeze()

    runtime = WorkerRuntime(runtime_root, frozen, authority_guard=guard)
    sock = socket.socket(fileno=channel_fd)
    if scenario == "oneshot":
        rc = runtime.serve_oneshot(sock)
        os.close(slot_fd)
    else:
        rc = runtime.serve_pool(sock, slot_fd=slot_fd, slot_index=slot_index)
    raise SystemExit(rc)
"""


def _register_all_12_noop() -> HandlerRegistry:
    reg = HandlerRegistry()
    for kind in OperationKind:
        reg.register(kind, lambda env, actor, fence, budget: HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT))
    return reg


def test_handler_registry_rejects_partial_sets() -> None:
    """``HandlerRegistry.freeze()`` must reject any registry missing even one OperationKind."""
    reg = HandlerRegistry()
    for kind in list(OperationKind)[:11]:
        reg.register(kind, lambda env, actor, fence, budget: HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT))

    with pytest.raises(ValueError, match="Missing handlers"):
        reg.freeze()

    full = _register_all_12_noop()
    frozen = full.freeze()
    assert len(frozen) == 12
    assert set(frozen.handlers.keys()) == set(OPERATION_CONTRACTS.keys())
    with pytest.raises(ValueError, match="Duplicate"):
        full.register(
            OperationKind.OBSERVE_SCOPE_STATE,
            lambda env, actor, fence, budget: HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT),
        )


def test_warm_idle_reuse_and_oneshot_retirement(tmp_path: Path) -> None:
    """Pool worker serves 2 requests on the same PID/slot; oneshot worker retires after 1."""
    runtime_root = tmp_path / "rt"
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True)
    script = _write_worker_script(tmp_path, "worker_stub.py", _NORMAL_WORKER_BODY)
    table = SlotLockTable(runtime_root)

    sandbox = WorkerSandbox(0, runtime_root, table, worker_command_builder=_script_command_builder(script))
    try:
        assert sandbox.spawn(executor_epoch=Epoch(1), owner_instance_id=_INSTANCE_ID, binding_key=_BINDING_KEY)
        assert sandbox.state is SlotState.WARM_IDLE
        first_pid = sandbox.worker_pid
        assert first_pid is not None
        assert table.is_slot_occupied(0) is True
        tag = decode_slot_tag(table.read_slot_tag(0) or b"")
        assert tag is not None and tag.pid == first_pid and tag.start_ticks == sandbox.worker_start_ticks

        obs_contract = OPERATION_CONTRACTS[OperationKind.OBSERVE_SCOPE_STATE]
        sandbox.send_request(_make_observe_envelope(request_id="req-1", tx_id="tx-1"), contract=obs_contract)
        assert sandbox.poll_interest() is not None
        ev1 = _poll_until_event(sandbox)
        assert ev1.authority_status is AuthorityStatus.CURRENT
        assert ev1.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert isinstance(ev1.payload, ObserveScopeStateResponsePayload)
        assert ev1.payload.quiescent is True
        assert sandbox.state is SlotState.WARM_IDLE
        assert sandbox.worker_pid == first_pid

        sandbox.send_request(_make_observe_envelope(request_id="req-2", tx_id="tx-2"), contract=obs_contract)
        ev2 = _poll_until_event(sandbox)
        assert ev2.request_id == RequestId("req-2")
        assert ev2.authority_status is AuthorityStatus.CURRENT
        assert ev2.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert sandbox.state is SlotState.WARM_IDLE
        assert sandbox.worker_pid == first_pid
    finally:
        sandbox.close()
        _wait_for_free(sandbox)
        table.close()

    assert table.is_slot_occupied(0) is False

    # Now exercise serve_oneshot directly over socketpair.
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    slot_fd = table.try_acquire_free_slot(1, initial_tag=b"oneshot")
    assert slot_fd is not None
    os.set_inheritable(child_sock.fileno(), True)
    os.set_inheritable(slot_fd, True)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(runtime_root), str(child_sock.fileno()), str(slot_fd), "1", "oneshot"],
        pass_fds=(child_sock.fileno(), slot_fd),
        close_fds=True,
        env=_child_env(),
    )
    child_sock.close()
    os.close(slot_fd)
    try:
        codec = SchemaCodec()
        env = _make_observe_envelope(request_id="req-oneshot", tx_id="tx-oneshot")
        encoded = codec.encode_bytes(RequestEnvelope[ObserveScopeStateRequestPayload], env, max_bytes=65_536)
        parent_sock.sendall(_pack_frame(0, encoded))
        raw = b""
        while True:
            chunk = parent_sock.recv(65_536)
            if not chunk:
                break
            raw += chunk
        magic, ver, flags, length, crc = struct.unpack(FRAME_HEADER_FORMAT, raw[:16])
        payload = raw[16 : 16 + length]
        assert magic == FRAME_MAGIC
        assert ver == PROTOCOL_VERSION
        assert flags == (FRAME_FLAG_RESPONSE | FRAME_FLAG_WORKER_RETIRING)
        assert (zlib.crc32(payload) & 0xFFFFFFFF) == crc
        res = codec.decode_bytes(ResponseEnvelope[ObserveScopeStateResponsePayload], payload, max_bytes=65_536)
        assert res.worker_slot is None
        assert res.worker_retiring is True
        assert res.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert proc.wait(timeout=5.0) == 0
    finally:
        parent_sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


@pytest.mark.parametrize("mode", ["read_only", "mutating"])
def test_fragmented_1byte_delivery_and_truncated_eof(tmp_path: Path, mode: str) -> None:
    """1-byte fragmented frame succeeds; truncated EOF emits conservative outcome and never reuses worker."""
    runtime_root = tmp_path / "rt"
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True)
    table = SlotLockTable(runtime_root)

    raw_worker_body = """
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
        behavior = sys.argv[5]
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
            "effect_status": "proven_no_effect" if req["operation_kind"] == "ObserveScopeState" else "committed",
            "reason": None,
            "worker_retiring": False,
            "payload": None,
        }
        payload = json.dumps(res_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        frame = struct.pack(
            FRAME_HEADER_FORMAT,
            FRAME_MAGIC,
            PROTOCOL_VERSION,
            FRAME_FLAG_RESPONSE,
            len(payload),
            zlib.crc32(payload) & 0xFFFFFFFF,
        ) + payload
        if behavior == "fragment1":
            for idx in range(len(frame)):
                sock.sendall(frame[idx : idx + 1])
                time.sleep(0.001)
            # Keep connection open for warm-idle verification until parent closes.
            sock.recv(1)
        elif behavior == "truncate":
            sock.sendall(frame[:20])
            sock.close()
        os.close(slot_fd)
    """
    script = _write_worker_script(tmp_path, f"raw_worker_{mode}.py", raw_worker_body)

    if mode == "read_only":
        contract = OPERATION_CONTRACTS[OperationKind.OBSERVE_SCOPE_STATE]

        def env_factory():
            return _make_observe_envelope(request_id="req-f1", tx_id="tx-f1")

        expected_trunc_effect = EffectStatus.PROVEN_NO_EFFECT
    else:
        contract = OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM]

        def env_factory():
            return _make_claim_envelope(request_id="req-f2", tx_id="tx-f2")

        expected_trunc_effect = EffectStatus.UNKNOWN

    # Part A: 1-byte fragmented delivery succeeds cleanly and returns to WARM_IDLE.
    sb_frag = WorkerSandbox(0, runtime_root, table, worker_command_builder=_script_command_builder(script, "fragment1"))
    try:
        assert sb_frag.spawn(executor_epoch=Epoch(1))
        sb_frag.send_request(env_factory(), contract=contract)
        ev = _poll_until_event(sb_frag)
        assert ev.authority_status is AuthorityStatus.CURRENT
        assert ev.reason is None
        assert sb_frag.state is SlotState.WARM_IDLE
    finally:
        sb_frag.close()
        _wait_for_free(sb_frag)

    # Part B: Truncated EOF emits conservative effect and forces DRAINING_EXIT -> FREE (never WARM_IDLE).
    sb_trunc = WorkerSandbox(0, runtime_root, table, worker_command_builder=_script_command_builder(script, "truncate"))
    try:
        assert sb_trunc.spawn(executor_epoch=Epoch(1))
        sb_trunc.send_request(env_factory(), contract=contract)
        ev = _poll_until_event(sb_trunc)
        assert ev.authority_status is AuthorityStatus.CURRENT
        assert ev.effect_status is expected_trunc_effect
        assert ev.reason == IsolationReasonCode.WORKER_FRAME_TRUNCATED.to_ref()
        assert sb_trunc.state in (SlotState.DRAINING_EXIT, SlotState.FREE)
        assert sb_trunc.state is not SlotState.WARM_IDLE
        _wait_for_free(sb_trunc)
    finally:
        sb_trunc.close()
        _wait_for_free(sb_trunc)
        table.close()


@pytest.mark.parametrize(
    ("fault", "expected_auth", "expected_reason"),
    [
        ("bad_request_id", AuthorityStatus.CURRENT, IsolationReasonCode.RESPONSE_IDENTITY_MISMATCH),
        ("bad_epoch", AuthorityStatus.STALE_FENCED, IsolationReasonCode.RESPONSE_IDENTITY_MISMATCH),
        ("bad_tx_id", AuthorityStatus.CURRENT, IsolationReasonCode.RESPONSE_IDENTITY_MISMATCH),
        ("trailing_byte", AuthorityStatus.CURRENT, IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR),
    ],
)
def test_spoofed_identity_and_trailing_byte_sigkill_no_reuse(
    tmp_path: Path,
    fault: str,
    expected_auth: AuthorityStatus,
    expected_reason: IsolationReasonCode,
) -> None:
    """Any identity mismatch or trailing garbage byte SIGKILLs the worker and yields UNKNOWN for mutating ops."""
    runtime_root = tmp_path / "rt"
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True)
    table = SlotLockTable(runtime_root)

    spoof_worker_body = """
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
        if fault == "bad_request_id":
            res_obj["request_id"] = "spoofed-req"
        elif fault == "bad_epoch":
            res_obj["executor_epoch"] = 999
        elif fault == "bad_tx_id":
            res_obj["tx_id"] = "spoofed-tx"
        payload = json.dumps(res_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        frame = struct.pack(
            FRAME_HEADER_FORMAT,
            FRAME_MAGIC,
            PROTOCOL_VERSION,
            FRAME_FLAG_RESPONSE,
            len(payload),
            zlib.crc32(payload) & 0xFFFFFFFF,
        ) + payload
        if fault == "trailing_byte":
            frame += b"X"
        sock.sendall(frame)
        # Sleep so parent must SIGKILL us (proving active kill, not voluntary exit).
        time.sleep(30.0)
    """
    script = _write_worker_script(tmp_path, f"spoof_{fault}.py", spoof_worker_body)
    sb = WorkerSandbox(0, runtime_root, table, worker_command_builder=_script_command_builder(script, fault))
    try:
        assert sb.spawn(executor_epoch=Epoch(1))
        claim_contract = OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM]
        sb.send_request(_make_claim_envelope(request_id="req-spoof", tx_id="tx-spoof"), contract=claim_contract)
        ev = _poll_until_event(sb)
        assert ev.authority_status is expected_auth
        assert ev.effect_status is EffectStatus.UNKNOWN
        assert ev.reason == expected_reason.to_ref()
        assert ev.payload is None
        assert sb.state is not SlotState.WARM_IDLE
        proc = sb._proc
        _wait_for_free(sb)
        assert proc is not None and proc.returncode == -signal.SIGKILL
        assert table.is_slot_occupied(0) is False
    finally:
        sb.close()
        _wait_for_free(sb)


@pytest.mark.parametrize(
    ("scenario", "expected_auth", "expected_effect", "has_payload", "marker_expected"),
    [
        (
            "pre_write_epoch_fence",
            AuthorityStatus.STALE_FENCED,
            EffectStatus.PROVEN_NO_EFFECT,
            False,
            False,
        ),
        (
            "pre_write_guard_fence",
            AuthorityStatus.STALE_FENCED,
            EffectStatus.PROVEN_NO_EFFECT,
            False,
            False,
        ),
        (
            "post_write_epoch_fence",
            AuthorityStatus.STALE_FENCED,
            EffectStatus.UNKNOWN,
            False,
            True,
        ),
        (
            "post_write_guard_fence",
            AuthorityStatus.STALE_FENCED,
            EffectStatus.UNKNOWN,
            False,
            True,
        ),
        (
            "post_write_exception",
            AuthorityStatus.CURRENT,
            EffectStatus.UNKNOWN,
            False,
            True,
        ),
        (
            "post_commit_epoch_flip",
            AuthorityStatus.STALE_FENCED,
            EffectStatus.COMMITTED,
            True,
            True,
        ),
    ],
)
def test_two_axis_fence_semantics(
    tmp_path: Path,
    scenario: str,
    expected_auth: AuthorityStatus,
    expected_effect: EffectStatus,
    has_payload: bool,
    marker_expected: bool,
) -> None:
    """Verify pre-write, post-write, exception, and post-commit epoch-flip two-axis outcomes."""
    runtime_root = tmp_path / "rt"
    shared_root = tmp_path / "shared"
    shared_root.mkdir()
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True)
    script = _write_worker_script(tmp_path, "worker_fence.py", _NORMAL_WORKER_BODY)
    table = SlotLockTable(runtime_root)

    sb = WorkerSandbox(0, runtime_root, table, worker_command_builder=_script_command_builder(script, scenario))
    try:
        assert sb.spawn(executor_epoch=Epoch(1), owner_instance_id=_INSTANCE_ID, binding_key=_BINDING_KEY)
        claim_contract = OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM]
        sb.send_request(_make_claim_envelope(shared_root=str(shared_root)), contract=claim_contract)
        ev = _poll_until_event(sb)
        assert ev.authority_status is expected_auth
        assert ev.effect_status is expected_effect
        if has_payload:
            assert isinstance(ev.payload, CommitClaimResponsePayload)
            assert ev.payload.decision is TxDecisionStatus.COMMITTED
        else:
            assert ev.payload is None
        assert (shared_root / "claim-marker.json").exists() is marker_expected
        # All fenced/error/unknown scenarios retire the worker (never return to WARM_IDLE).
        assert sb.state is not SlotState.WARM_IDLE
        _wait_for_free(sb)
    finally:
        sb.close()
        _wait_for_free(sb)


def test_expired_claim_never_starts_in_worker(tmp_path: Path) -> None:
    runtime_root = tmp_path / "rt"
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True)
    script = _write_worker_script(tmp_path, "worker_expired.py", _NORMAL_WORKER_BODY)
    table = SlotLockTable(runtime_root)
    sb = WorkerSandbox(
        0,
        runtime_root,
        table,
        worker_command_builder=_script_command_builder(script, "post_write_exception"),
    )
    try:
        assert sb.spawn(executor_epoch=Epoch(1), owner_instance_id=_INSTANCE_ID, binding_key=_BINDING_KEY)
        expired = replace(_make_claim_envelope(shared_root=str(tmp_path)), deadline_mono=time.monotonic() - 1)
        sb.send_request(expired, contract=OPERATION_CONTRACTS[OperationKind.COMMIT_CLAIM])
        event = _poll_until_event(sb)
        assert event.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert event.reason == IsolationReasonCode.REQUEST_EXPIRED.to_ref()
        assert not (tmp_path / "claim-marker.json").exists()
    finally:
        sb.close()
        _wait_for_free(sb)
        table.close()


def test_cross_restart_foreign_occupied_and_exact_termination(tmp_path: Path) -> None:
    """Fresh SlotLockTable detects inherited slot lock as FOREIGN_OCCUPIED until child exits."""
    runtime_root = tmp_path / "rt"
    old_table = SlotLockTable(runtime_root)
    slot_fd = old_table.try_acquire_free_slot(0, initial_tag=b"")
    assert slot_fd is not None
    os.set_inheritable(slot_fd, True)

    holder_script = _write_worker_script(
        tmp_path,
        "holder.py",
        """
        import os, sys, time
        slot_fd = int(sys.argv[1])
        os.set_inheritable(slot_fd, False)
        time.sleep(60.0)
        """,
    )
    proc = subprocess.Popen(
        [sys.executable, str(holder_script), str(slot_fd)],
        pass_fds=(slot_fd,),
        close_fds=True,
        env=_child_env(),
    )
    try:
        scope = current_process_scope()
        obs = observe_process_identity(proc.pid)
        assert obs.state == "present" and obs.stat is not None
        tag = SlotOwnerTag(
            protocol_version=PROTOCOL_VERSION,
            phase="active",
            slot_index=0,
            executor_epoch=Epoch(1),
            owner_instance_id=_INSTANCE_ID,
            host_id=HostId(scope.host_id),
            boot_id=BootId(scope.boot_id),
            pid_ns=scope.pid_ns_inode,
            pid=proc.pid,
            start_ticks=obs.stat.start_time_ticks,
            binding_key=_BINDING_KEY,
        )
        old_table.update_slot_tag(slot_fd, encode_slot_tag(tag))
    finally:
        os.close(slot_fd)

    try:
        # Simulate restart with a brand-new SlotLockTable.
        restarted = SlotLockTable(runtime_root)
        probed = restarted.probe_all_slots({})
        assert probed[0] is not None and probed[0].slot_index == 0
        assert probed[1] is None and probed[2] is None and probed[3] is None

        # Ownership check: passing our child's PID marks slot 0 as owned (not foreign); wrong PID is foreign.
        assert restarted.probe_all_slots({0: proc.pid})[0] is None
        assert restarted.probe_all_slots({0: proc.pid + 9999})[0] is not None

        # Sandbox marks slot 0 FOREIGN_OCCUPIED and cannot spawn into it.
        sb = WorkerSandbox(0, runtime_root, restarted)
        assert sb.spawn(executor_epoch=Epoch(2)) is False
        assert sb.state is SlotState.FOREIGN_OCCUPIED

        # Corrupt tag in slot 1 is still fail-closed FOREIGN_OCCUPIED and refuses blind kill.
        corrupt_fd = restarted.try_acquire_free_slot(1, initial_tag=b"{not-valid-json")
        assert corrupt_fd is not None
        try:
            assert restarted.probe_all_slots({})[1] is not None
            assert restarted.terminate_foreign_slot(1) is False
        finally:
            os.close(corrupt_fd)
        assert restarted.probe_all_slots({})[1] is None

        # Terminate exact foreign occupant in slot 0; slot only frees after process exits.
        assert restarted.terminate_foreign_slot(0, sig=signal.SIGKILL) is True
        proc.wait(timeout=5.0)
        _wait_for(lambda: not restarted.is_slot_occupied(0))
        _wait_for_free(sb)
        assert restarted.probe_all_slots({})[0] is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_serve_pool_updates_and_clears_slot_owner_binding_key(tmp_path: Path) -> None:
    """Worker updates ``slot_fd`` with current ``binding_key`` before handler and clears it on warm idle."""
    runtime_root = tmp_path / "rt-tag-update"
    marker_dir = tmp_path / "markers-tag-update"
    release_file = tmp_path / "release-tag-update"
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True)
    table = SlotLockTable(runtime_root)

    tag_worker_body = """
        import os, socket, sys, time
        from pathlib import Path
        from qqtools.plugins.qexp.isolation.contracts import ObserveScopeStateResponsePayload, OperationKind
        from qqtools.plugins.qexp.isolation.worker import HandlerRegistry, HandlerResult, WorkerRuntime
        from qqtools.plugins.qexp.kernel import EffectStatus, ProofVerdict

        runtime_root = Path(sys.argv[1])
        channel_fd = int(sys.argv[2])
        slot_fd = int(sys.argv[3])
        slot_index = int(sys.argv[4])
        marker_dir = Path(sys.argv[5])
        release_file = Path(sys.argv[6])

        def handle_observe(env, actor, fence, budget):
            if env.binding_key.project_id.value == "proj-b":
                marker_dir.mkdir(parents=True, exist_ok=True)
                (marker_dir / "b.in_handler").write_text("1", encoding="utf-8")
                while not release_file.exists():
                    time.sleep(0.01)
            return HandlerResult(
                effect_status=EffectStatus.PROVEN_NO_EFFECT,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind=env.payload.scope_kind,
                    verdict=ProofVerdict.VERIFIED,
                    quiescent=True,
                ),
            )

        reg = HandlerRegistry()
        for kind in OperationKind:
            if kind is OperationKind.OBSERVE_SCOPE_STATE:
                reg.register(kind, handle_observe)
            else:
                reg.register(
                    kind,
                    lambda env, actor, fence, budget: HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT),
                )
        runtime = WorkerRuntime(runtime_root, reg.freeze())
        raise SystemExit(runtime.serve_pool(socket.socket(fileno=channel_fd), slot_fd=slot_fd, slot_index=slot_index))
    """
    script = _write_worker_script(tmp_path, "worker_tag_update.py", tag_worker_body)
    sb = WorkerSandbox(
        0,
        runtime_root,
        table,
        worker_command_builder=_script_command_builder(script, str(marker_dir), str(release_file)),
    )
    obs_contract = OPERATION_CONTRACTS[OperationKind.OBSERVE_SCOPE_STATE]
    try:
        assert sb.spawn(executor_epoch=Epoch(1), owner_instance_id=_INSTANCE_ID, binding_key=_BINDING_KEY)
        sb.send_request(_make_observe_envelope(request_id="req-a", tx_id="tx-a"), contract=obs_contract)
        _poll_until_event(sb)
        assert sb.state is SlotState.WARM_IDLE
        _wait_for(
            lambda: (tag := decode_slot_tag(table.read_slot_tag(0) or b"")) is not None and tag.binding_key is None,
            timeout_s=2.0,
        )

        binding_b = BindingKey(runtime_id=_RUNTIME_ID, project_id=ProjectId("proj-b"), binding_gen=Incarnation("gen-b"))
        env_b = RequestEnvelope(
            protocol_version=PROTOCOL_VERSION,
            runtime_id=_RUNTIME_ID,
            executor_epoch=Epoch(1),
            request_id=RequestId("req-b"),
            tx_id=TxId("tx-b"),
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            binding_key=binding_b,
            canonical_shared_root="/tmp/shared",
            registry_revision=Revision(1),
            delegator_principal=PrincipalKind.LIVE_AGENT,
            binding_enabled=True,
            source_revisions={},
            deadline_mono=time.monotonic() + 5.0,
            payload=ObserveScopeStateRequestPayload(scope_kind="quiescence"),
        )
        sb.send_request(env_b, contract=obs_contract)
        _wait_for(lambda: (marker_dir / "b.in_handler").exists(), timeout_s=5.0)
        in_handler_tag = decode_slot_tag(table.read_slot_tag(0) or b"")
        assert in_handler_tag is not None
        assert in_handler_tag.binding_key == binding_b
        assert in_handler_tag.owner_instance_id == _INSTANCE_ID

        release_file.write_text("go", encoding="utf-8")
        ev_b = _poll_until_event(sb)
        assert ev_b.effect_status is EffectStatus.PROVEN_NO_EFFECT
        _wait_for(
            lambda: (tag := decode_slot_tag(table.read_slot_tag(0) or b"")) is not None and tag.binding_key is None,
            timeout_s=2.0,
        )
    finally:
        release_file.write_text("go", encoding="utf-8")
        sb.close()
        _wait_for_free(sb)
        table.close()


def test_worker_never_truncates_slot_fd_and_reconciles_empty_slot_tag(tmp_path: Path) -> None:
    """``worker.py`` updates ``active.json`` atomically without truncating ``slot_fd``; empty tags fail closed."""
    from qqtools.plugins.qexp.isolation.sandbox import SlotAssignmentRecord

    worker_src = (REPO_ROOT / "src/qqtools/plugins/qexp/isolation/worker.py").read_text(encoding="utf-8")
    assert "ftruncate" not in worker_src

    runtime_root = tmp_path / "rt-i1-empty"
    release_file = tmp_path / "rel-i1-empty"
    holder_script = _write_worker_script(
        tmp_path,
        "holder_i1_empty.py",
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
    table = SlotLockTable(runtime_root)
    slot_fd = table.try_acquire_free_slot(0, initial_tag=b"")
    assert slot_fd is not None
    os.set_inheritable(slot_fd, True)
    proc = subprocess.Popen(
        [sys.executable, str(holder_script), str(slot_fd), str(release_file)],
        pass_fds=(slot_fd,),
        close_fds=True,
        env=_child_env(),
    )
    os.close(slot_fd)

    try:
        scope = current_process_scope()
        obs = observe_process_identity(proc.pid)
        assert obs.state == "present" and obs.stat is not None
        binding_b = BindingKey(runtime_id=_RUNTIME_ID, project_id=ProjectId("proj-b"), binding_gen=Incarnation("gen-b"))

        # Empty slot_fd with no active.json / assign.json stays empty (unidentifiable fail-closed).
        empty_info = table.probe_all_slots({})[0]
        assert empty_info is not None and empty_info.raw_tag == b""
        assert table.terminate_foreign_slot(0) is False

        # Empty slot_fd with live verified assign.json attributes proj-b while still refusing blind kill.
        table.write_slot_assignment(
            SlotAssignmentRecord(
                protocol_version=PROTOCOL_VERSION,
                phase="assigned",
                slot_index=0,
                executor_epoch=Epoch(1),
                host_id=HostId(scope.host_id),
                boot_id=BootId(scope.boot_id),
                pid_ns=scope.pid_ns_inode,
                pid=proc.pid,
                start_ticks=obs.stat.start_time_ticks,
                binding_key=binding_b,
                request_id=RequestId("req-b-empty"),
                tx_id=TxId("tx-b-empty"),
            )
        )
        reconciled = table.probe_all_slots({})[0]
        assert reconciled is not None
        tag = decode_slot_tag(reconciled.raw_tag)
        assert tag is not None
        assert tag.binding_key == binding_b
        assert tag.pid == proc.pid
        assert table.terminate_foreign_slot(0) is False
    finally:
        release_file.write_text("go", encoding="utf-8")
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5.0)
