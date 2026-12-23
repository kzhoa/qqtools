"""Integration tests for ``qexp_v2.isolation.{pool, oneshot, __init__}``.

Covers:
1. Full ``isolation.__all__`` public export surface (zero private symbols) and import hygiene.
2. Three-port equivalence across ``PooledWorkerPort``, ``OneShotIsolatedPort``, and
   ``InProcessProjectPort`` sharing ``validate_port_request()`` and ``AdmitSend``.
3. 2-hang and 4-hang across control-plane restart (4-slot hard cap, ``FOREIGN_OCCUPIED``,
   auto-recovery to ``FREE`` on ``poll()``, per-binding ``<= 1`` in-flight, ``max_idle_workers``).
4. Bounded 3.0s 4-step shutdown with 2.0s ``stop_epoch`` skipping stuck P1/P2 while healthy B
   publishes its stop snapshot using remaining slots.
5. ``OneShotIsolatedPort --timeout`` bounding without touching Agent's 4 slot locks.
6. ``InProcessProjectPort`` ``ContextVar`` isolation and two-axis epoch fencing.
"""

from __future__ import annotations

import ast
import contextvars
import gc
import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import _pkg
from qqtools.plugins.qexp import isolation as iso
from qqtools.plugins.qexp.isolation import (
    OPERATION_CONTRACTS,
    PROTOCOL_VERSION,
    SHUTDOWN_TOTAL_BUDGET_SECONDS,
    WORKER_SLOT_CAPACITY,
    AdmitSend,
    AdvanceObligationStepRequestPayload,
    AuthoritySnapshot,
    BindingKey,
    CommitClaimRequestPayload,
    CommitClaimResponsePayload,
    CommitSendGate,
    CommitTerminalAttemptRequestPayload,
    ContractViolationError,
    EpochFenceStore,
    HandlerRegistry,
    HandlerResult,
    IsolationReasonCode,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OneShotIsolatedPort,
    OperationKind,
    PooledWorkerPort,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishMachineSnapshotResponsePayload,
    SendGateTicket,
    SendGateTokenReusedError,
    SlotLockTable,
    SlotOwnerTag,
    SlotState,
    arbiter,
    codec,
    contracts,
    decode_slot_tag,
    encode_slot_tag,
    oneshot,
    pool,
    sandbox,
    send_gate,
    worker,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AuthorityStatus,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Generation,
    Incarnation,
    InstanceId,
    MachineName,
    OperationId,
    PrincipalKind,
    ProjectId,
    ProofVerdict,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    effective_capabilities,
)
from qqtools.plugins.qexp.storage.errors import MutationFenceError
from qqtools.plugins.qexp.storage.os_env import current_process_scope
from tests.helpers.qexp.in_process_port import InProcessProjectPort

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
ISOLATION_PKG_DIR = SRC_ROOT / "qqtools" / "plugins" / "qexp" / "isolation"

_RUNTIME_ID = RuntimeId("a" * 64)
_INSTANCE_ID = InstanceId("b" * 32)
_DIGEST = Digest("c" * 64)
_MACHINE = MachineName("m1")
_TASK_ID = TaskId("0123456789ab")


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
            "pool",
            str(runtime_root),
            str(channel_fd),
            str(slot_fd),
            str(slot_index),
            *extra_args,
        )

    return _build


def _oneshot_script_builder(script: Path, *extra_args: str):
    def _build(runtime_root: Path, channel_fd: int) -> tuple[str, ...]:
        return (
            sys.executable,
            str(script),
            "oneshot",
            str(runtime_root),
            str(channel_fd),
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


def _poll_until_events(port: PooledWorkerPort | InProcessProjectPort, count: int = 1, *, timeout_s: float = 5.0):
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


def _mint_admit_send(
    request: PortRequest[Any],
    *,
    epoch: Epoch,
    instance_id: InstanceId = _INSTANCE_ID,
    acquisition_id: str = "acq-1",
) -> AdmitSend:
    gate = CommitSendGate()
    spec = gate.prepare_gate_spec(
        request,
        acquisition_id=AcquisitionId(acquisition_id),
        expected_rev=ExpectedRevision(Revision(0)),
        executor_epoch=epoch,
        owner_instance_id=instance_id,
    )
    ticket = SendGateTicket(
        acquisition_id=spec.acquisition_id,
        committed_rev=Revision(1),
        tx_id=spec.tx_id,
        request_id=spec.request_id,
        executor_epoch=spec.executor_epoch,
        registry_revision=spec.registry_revision,
        binding_key=spec.binding_key,
        op_id=OperationId("op-gate-1"),
        owner_instance_id=spec.owner_instance_id,
    )
    snapshot = AuthoritySnapshot(
        owner_instance_id=instance_id,
        executor_epoch=epoch,
        registry_revision=request.registry_revision,
        binding_key=request.binding_key,
        binding_enabled=True,
    )
    decision = gate.verify_and_admit(ticket, snapshot, request)
    assert isinstance(decision, AdmitSend)
    return decision


def _make_observe_request(
    project: str = "proj-b",
    *,
    request_id: str = "req-obs-1",
    tx_id: str = "tx-obs-1",
    delegator: PrincipalKind = PrincipalKind.LIVE_AGENT,
    binding_enabled: bool = True,
    payload: Any = None,
) -> PortRequest[Any]:
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=delegator)
    return PortRequest(
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=_binding(project),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=delegator,
        actor_capabilities=caps,
        binding_enabled=binding_enabled,
        source_revisions={},
        payload=ObserveScopeStateRequestPayload(scope_kind="quiescence") if payload is None else payload,
    )


def _make_claim_request(
    project: str = "proj-b",
    *,
    request_id: str = "req-claim-1",
    tx_id: str = "tx-claim-1",
) -> PortRequest[CommitClaimRequestPayload]:
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
    return PortRequest(
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.COMMIT_CLAIM,
        binding_key=_binding(project),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        actor_capabilities=caps,
        binding_enabled=True,
        source_revisions={},
        payload=CommitClaimRequestPayload(
            task_id=_TASK_ID,
            acquisition_id=AcquisitionId("acq-1"),
            machine_name=_MACHINE,
            lane="gpu",
            expected_task_rev=ExpectedRevision(Revision(0)),
            claim_digest=_DIGEST,
            gpu_ids=(0,),
            cpu_count=1,
        ),
    )


def _make_stop_snapshot_request(
    project: str,
    *,
    request_id: str,
    tx_id: str,
    stop_snapshot: bool = True,
    seq: int = 1,
) -> PortRequest[PublishMachineSnapshotRequestPayload]:
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)
    return PortRequest(
        request_id=RequestId(request_id),
        tx_id=TxId(tx_id),
        operation_kind=OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        binding_key=_binding(project),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        actor_capabilities=caps,
        binding_enabled=True,
        source_revisions={},
        payload=PublishMachineSnapshotRequestPayload(
            machine_name=_MACHINE,
            instance_id=_INSTANCE_ID,
            snapshot_seq=Revision(seq),
            stop_snapshot=stop_snapshot,
            observed_at="2026-12-21T00:00:00Z",
        ),
    )


def _make_terminal_close_request(
    *,
    delegator: PrincipalKind = PrincipalKind.CLI_DRAIN,
) -> PortRequest[CommitTerminalAttemptRequestPayload]:
    from qqtools.plugins.qexp.kernel import AttemptId

    caps = effective_capabilities(PrincipalKind.WORKER, delegator=delegator)
    return PortRequest(
        request_id=RequestId("req-term-1"),
        tx_id=TxId("tx-term-1"),
        operation_kind=OperationKind.COMMIT_TERMINAL_ATTEMPT,
        binding_key=_binding("proj-b"),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=delegator,
        actor_capabilities=caps,
        binding_enabled=True,
        source_revisions={},
        payload=CommitTerminalAttemptRequestPayload(
            mode="close_unconsumed_launch",
            task_id=_TASK_ID,
            attempt_id=AttemptId(_TASK_ID, 1),
            fencing_token=FencingToken(1),
            transition_digest=_DIGEST,
        ),
    )


def _make_obligation_request(
    *,
    obligation_kind: str = "ready_index_build",
    delegator: PrincipalKind = PrincipalKind.LIVE_AGENT,
    binding_enabled: bool = False,
    draining_only: bool = True,
) -> PortRequest[AdvanceObligationStepRequestPayload]:
    caps = effective_capabilities(PrincipalKind.WORKER, delegator=delegator)
    return PortRequest(
        request_id=RequestId("req-obl-1"),
        tx_id=TxId("tx-obl-1"),
        operation_kind=OperationKind.ADVANCE_OBLIGATION_STEP,
        binding_key=_binding("proj-b"),
        canonical_shared_root="/tmp/shared",
        registry_revision=Revision(1),
        delegator_principal=delegator,
        actor_capabilities=caps,
        binding_enabled=binding_enabled,
        source_revisions={},
        payload=AdvanceObligationStepRequestPayload(
            obligation_id=OperationId("obl-1"),
            obligation_kind=obligation_kind,
            generation=Generation(1),
            phase="start",
            draining_only=draining_only,
        ),
    )


_WORKER_STUB_BODY = """
    import os, socket, sys, time
    from pathlib import Path
    from qqtools.plugins.qexp.isolation.contracts import (
        CommitClaimResponsePayload,
        ObserveScopeStateResponsePayload,
        OperationKind,
        PublishMachineSnapshotResponsePayload,
    )
    from qqtools.plugins.qexp.isolation.worker import (
        HandlerRegistry,
        HandlerResult,
        WorkerRuntime,
    )
    from qqtools.plugins.qexp.kernel import (
        EffectStatus,
        ProofVerdict,
        TxDecisionStatus,
    )

    mode = sys.argv[1]
    runtime_root = Path(sys.argv[2])
    channel_fd = int(sys.argv[3])
    if mode == "pool":
        slot_fd = int(sys.argv[4])
        slot_index = int(sys.argv[5])
        extra = sys.argv[6:]
    else:
        slot_fd = -1
        slot_index = -1
        extra = sys.argv[4:]

    marker_dir = Path(extra[0]) if extra and extra[0] else None
    hang_projects = set(extra[1].split(",")) if len(extra) > 1 and extra[1] else set()
    hang_always = "*" in hang_projects

    def _maybe_hang(env):
        proj = env.binding_key.project_id.value
        if hang_always or proj in hang_projects:
            if marker_dir is not None:
                marker_dir.mkdir(parents=True, exist_ok=True)
                (marker_dir / f"{proj}.ready").write_text(str(os.getpid()), encoding="utf-8")
            time.sleep(60.0)

    def noop(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT)

    def handle_observe(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(
                scope_kind=env.payload.scope_kind,
                verdict=ProofVerdict.VERIFIED,
                quiescent=True,
            ),
        )

    def handle_claim(env, actor, fence, budget):
        _maybe_hang(env)
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=CommitClaimResponsePayload(
                task_id=env.payload.task_id,
                acquisition_id=env.payload.acquisition_id,
                decision=TxDecisionStatus.COMMITTED,
            ),
        )

    def handle_snapshot(env, actor, fence, budget):
        _maybe_hang(env)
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
        if kind is OperationKind.OBSERVE_SCOPE_STATE:
            reg.register(kind, handle_observe)
        elif kind is OperationKind.COMMIT_CLAIM:
            reg.register(kind, handle_claim)
        elif kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            reg.register(kind, handle_snapshot)
        else:
            reg.register(kind, noop)
    runtime = WorkerRuntime(runtime_root, reg.freeze())
    sock = socket.socket(fileno=channel_fd)
    if mode == "pool":
        rc = runtime.serve_pool(sock, slot_fd=slot_fd, slot_index=slot_index)
    else:
        rc = runtime.serve_oneshot(sock)
    raise SystemExit(rc)
"""


def _build_inprocess_registry() -> HandlerRegistry:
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

    def handle_claim(env, actor, fence, budget):
        return HandlerResult(
            effect_status=EffectStatus.COMMITTED,
            payload=CommitClaimResponsePayload(
                task_id=env.payload.task_id,
                acquisition_id=env.payload.acquisition_id,
                decision=TxDecisionStatus.COMMITTED,
            ),
        )

    def handle_snapshot(env, actor, fence, budget):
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
        if kind is OperationKind.OBSERVE_SCOPE_STATE:
            reg.register(kind, handle_observe)
        elif kind is OperationKind.COMMIT_CLAIM:
            reg.register(kind, handle_claim)
        elif kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            reg.register(kind, handle_snapshot)
        else:
            reg.register(kind, noop)
    return reg


# ---------------------------------------------------------------------------
# 1. Export Surface & Static Hygiene
# ---------------------------------------------------------------------------


def test_isolation_public_exports_and_import_hygiene() -> None:
    """``isolation.__all__`` exports every public symbol of all 8 submodules with zero private names."""
    submodules = (codec, contracts, send_gate, arbiter, sandbox, worker, pool, oneshot)
    expected: set[str] = set()
    for mod in submodules:
        expected.update(mod.__all__)

    actual = set(iso.__all__)
    assert len(iso.__all__) == len(actual), "Duplicate entries in isolation.__all__"
    assert all(not name.startswith("_") for name in iso.__all__)
    assert actual == expected
    for name in iso.__all__:
        assert hasattr(iso, name), f"Missing exported attribute: {name}"

    forbidden_modules = {
        "fcntl",
        "json",
        "hashlib",
        "threading",
        "asyncio",
        "importlib",
        "machine",
        "project",
        "projections",
        "execution",
        "agent",
        "app",
        "entry",
    }
    for rel in ("pool.py", "oneshot.py", "__init__.py"):
        src = (ISOLATION_PKG_DIR / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules, f"{rel}: forbidden import {alias.name}"
                    assert "qqtools.plugins.qexp" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module is not None:
                    assert node.module.split(".")[0] not in forbidden_modules, f"{rel}: forbidden import {node.module}"
                    assert "qqtools.plugins.qexp" not in node.module
                elif node.level >= 2 and node.module is not None:
                    assert node.module.split(".")[0] not in forbidden_modules, f"{rel}: forbidden sibling {node.module}"
            elif isinstance(node, ast.Attribute) and node.attr == "resolve":
                raise AssertionError(f"{rel}: forbidden .resolve() call")


# ---------------------------------------------------------------------------
# 2. Three-Port Equivalence Parametrized Matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("port_kind", ["pooled", "oneshot", "inprocess"])
def test_three_port_contract_equivalence(tmp_path: Path, port_kind: str) -> None:
    """All three ports enforce identical ``validate_port_request`` and ``AdmitSend`` rules."""
    runtime_root = tmp_path / f"rt-{port_kind}"
    script = _write_script(tmp_path, f"worker_{port_kind}.py", _WORKER_STUB_BODY)
    epoch_store = EpochFenceStore(runtime_root)

    pooled: PooledWorkerPort | None = None
    inproc: InProcessProjectPort | None = None
    shot: OneShotIsolatedPort | None = None

    if port_kind == "pooled":
        pooled = PooledWorkerPort(
            runtime_root,
            runtime_id=_RUNTIME_ID,
            owner_instance_id=_INSTANCE_ID,
            worker_command_builder=_pool_script_builder(script),
            worker_env=_child_env(),
        )
        active_epoch = pooled.begin_epoch()
    elif port_kind == "oneshot":
        active_epoch = Epoch(1)
        epoch_store.publish(active_epoch, active=True, mode="normal")
        shot = OneShotIsolatedPort(
            runtime_root,
            runtime_id=_RUNTIME_ID,
            worker_command_builder=_oneshot_script_builder(script),
            worker_env=_child_env(),
        )
    else:
        inproc = InProcessProjectPort(
            _build_inprocess_registry().freeze(),
            runtime_root=runtime_root,
            runtime_id=_RUNTIME_ID,
        )
        active_epoch = inproc.begin_epoch()

    def _invoke(request: PortRequest[Any], *, gate_token: AdmitSend | None = None) -> PortEvent[Any]:
        if pooled is not None:
            pooled.submit(request, gate_token=gate_token)
            return _poll_until_events(pooled, 1)[0]
        if inproc is not None:
            inproc.submit(request, gate_token=gate_token)
            return _poll_until_events(inproc, 1)[0]
        assert shot is not None
        return shot.execute(request, timeout_seconds=5.0, gate_token=gate_token)

    try:
        # 1. Valid read-only request succeeds.
        ev_ok = _invoke(_make_observe_request())
        assert ev_ok.authority_status is AuthorityStatus.CURRENT
        assert ev_ok.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert isinstance(ev_ok.payload, ObserveScopeStateResponsePayload)

        # 2. Missing AdmitSend on COMMIT_CLAIM denied.
        claim_req = _make_claim_request(request_id="req-claim-missing", tx_id="tx-claim-missing")
        with pytest.raises(ContractViolationError) as exc_missing:
            _invoke(claim_req, gate_token=None)
        assert exc_missing.value.reason == IsolationReasonCode.COMMIT_SEND_GATE_STALE.to_ref()

        # 3. Single AdmitSend succeeds once, reused AdmitSend raises SendGateTokenReusedError.
        claim_req_2 = _make_claim_request(request_id="req-claim-ok", tx_id="tx-claim-ok")
        token = _mint_admit_send(claim_req_2, epoch=active_epoch)
        ev_claim = _invoke(claim_req_2, gate_token=token)
        assert ev_claim.authority_status is AuthorityStatus.CURRENT
        assert ev_claim.effect_status is EffectStatus.COMMITTED
        assert isinstance(ev_claim.payload, CommitClaimResponsePayload)
        with pytest.raises(SendGateTokenReusedError):
            _invoke(claim_req_2, gate_token=token)

        # 4. #10 close_unconsumed_launch denied for CLI_DRAIN.
        with pytest.raises(ContractViolationError) as exc_term:
            _invoke(_make_terminal_close_request(delegator=PrincipalKind.CLI_DRAIN))
        assert exc_term.value.reason == IsolationReasonCode.CAPABILITY_DENIED.to_ref()

        # 5. #11 ALLOW_DRAINING rejects ready_index_build.
        with pytest.raises(ContractViolationError) as exc_drain:
            _invoke(_make_obligation_request(obligation_kind="ready_index_build", binding_enabled=False))
        assert exc_drain.value.reason == IsolationReasonCode.ALLOW_DRAINING_VIOLATION.to_ref()

        # 6. Wrong payload type rejected.
        bad_type_req = _make_observe_request(
            payload=PublishMachineSnapshotRequestPayload(
                machine_name=_MACHINE,
                instance_id=_INSTANCE_ID,
                snapshot_seq=Revision(1),
                stop_snapshot=False,
                observed_at="2026-12-21T00:00:00Z",
            )
        )
        with pytest.raises(ContractViolationError) as exc_type:
            _invoke(bad_type_req)
        assert exc_type.value.reason == IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref()

        # 7. Bad payload value (NUL byte inside string field) rejected.
        bad_val_req = _make_observe_request(
            payload=ObserveScopeStateRequestPayload(scope_kind="quiescence", scope_keys=("ok\x00bad",))
        )
        with pytest.raises(ContractViolationError) as exc_val:
            _invoke(bad_val_req)
        assert exc_val.value.reason == IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref()
    finally:
        if pooled is not None:
            pooled.close()
        if inproc is not None:
            inproc.close()


# ---------------------------------------------------------------------------
# 3. 2-Hang & 4-Hang Across Control-Plane Restart
# ---------------------------------------------------------------------------


def test_two_hang_across_restart_keeps_four_slot_cap(tmp_path: Path) -> None:
    """Dropping old port with 2 hung workers yields 2 FOREIGN_OCCUPIED, 2 free slots, never a 5th."""
    runtime_root = tmp_path / "rt-2hang"
    marker_dir = tmp_path / "markers-2hang"
    script = _write_script(tmp_path, "worker_2hang.py", _WORKER_STUB_BODY)

    old_port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir), "proj-p1,proj-p2"),
        worker_env=_child_env(),
    )
    old_epoch = old_port.begin_epoch()
    r1 = old_port.submit(_make_observe_request("proj-p1", request_id="req-p1", tx_id="tx-p1"))
    r2 = old_port.submit(_make_observe_request("proj-p2", request_id="req-p2", tx_id="tx-p2"))
    assert {r1.worker_slot, r2.worker_slot} == {0, 1}

    # Verify per-binding <= 1 in-flight enforcement before restart.
    with pytest.raises(ContractViolationError) as exc_dup:
        old_port.submit(_make_observe_request("proj-p1", request_id="req-p1-dup", tx_id="tx-p1-dup"))
    assert exc_dup.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()

    _wait_for(lambda: (marker_dir / "proj-p1.ready").exists() and (marker_dir / "proj-p2.ready").exists())
    old_interests = old_port.poll_interests()
    assert len(old_interests) == 2

    # Simulate abrupt control-plane restart without calling close().
    del old_port
    gc.collect()

    new_port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir), "proj-p1,proj-p2"),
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
        assert set(snap.blocking_project_ids) == {ProjectId("proj-p1"), ProjectId("proj-p2")}

        # Healthy binding B proceeds on slot 2 or 3 (never spawning a 5th worker).
        receipt_b = new_port.submit(_make_observe_request("proj-b", request_id="req-b", tx_id="tx-b"))
        assert receipt_b.worker_slot in (2, 3)
        ev_b = _poll_until_events(new_port, 1)[0]
        assert ev_b.authority_status is AuthorityStatus.CURRENT
        assert ev_b.effect_status is EffectStatus.PROVEN_NO_EFFECT

        # Once the killed foreign workers release their inherited locks, poll() recovers slots 0 & 1;
        # healthy B's slot remains WARM_IDLE (max_idle_workers=1).
        _wait_for(
            lambda: (new_port.poll(), new_port.health_snapshot().foreign_occupied_slot_count == 0)[1],
            timeout_s=5.0,
        )
        recovered = new_port.health_snapshot()
        assert recovered.foreign_occupied_slot_count == 0
        assert recovered.idle_worker_count == 1
        assert recovered.free_slot_count == 3
        assert recovered.slot_states[0].state == SlotState.FREE.value
        assert recovered.slot_states[1].state == SlotState.FREE.value
        assert recovered.envelope == "healthy"
    finally:
        new_port.close()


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


def test_four_hang_across_restart_refuses_fifth_and_recovers_one_slot(tmp_path: Path) -> None:
    """4 unkillable occupied slots report exceeded/0 free, refuse 5th worker, and recover 1 slot on poll()."""
    runtime_root = tmp_path / "rt-4hang"
    release_dir = tmp_path / "release-4hang"
    release_dir.mkdir()
    holder_script = _write_script(
        tmp_path,
        "slot_holder.py",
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
    script = _write_script(tmp_path, "worker_4hang.py", _WORKER_STUB_BODY)

    table = SlotLockTable(runtime_root)
    procs: list[subprocess.Popen[bytes]] = []
    release_files = [release_dir / f"rel-{i}" for i in range(WORKER_SLOT_CAPACITY)]
    for i in range(WORKER_SLOT_CAPACITY):
        procs.append(_spawn_unverified_slot_holder(table, i, holder_script, release_files[i]))

    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        port.begin_epoch()
        snap = port.health_snapshot()
        assert snap.foreign_occupied_slot_count == 4
        assert snap.free_slot_count == 0
        assert snap.envelope == "exceeded"

        # Must refuse to spawn a 5th worker.
        with pytest.raises(ContractViolationError) as exc_sat:
            port.submit(_make_observe_request("proj-b", request_id="req-5th", tx_id="tx-5th"))
        assert exc_sat.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()

        # Unblock slot 2 only -> poll() auto-recovers slot 2 to FREE while 0,1,3 remain FOREIGN_OCCUPIED.
        release_files[2].write_text("go", encoding="utf-8")
        procs[2].wait(timeout=5.0)
        _wait_for(lambda: (port.poll(), port.health_snapshot().free_slot_count == 1)[1], timeout_s=5.0)
        mid = port.health_snapshot()
        assert mid.foreign_occupied_slot_count == 3
        assert mid.free_slot_count == 1
        assert mid.envelope == "degraded"
        assert mid.slot_states[2].state == SlotState.FREE.value

        receipt = port.submit(_make_observe_request("proj-b", request_id="req-rec", tx_id="tx-rec"))
        assert receipt.worker_slot == 2
        ev = _poll_until_events(port, 1)[0]
        assert ev.authority_status is AuthorityStatus.CURRENT
        assert ev.effect_status is EffectStatus.PROVEN_NO_EFFECT
    finally:
        for rf in release_files:
            rf.write_text("go", encoding="utf-8")
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5.0)
        port.close()


# ---------------------------------------------------------------------------
# 4. 3.0s Bounded Shutdown + 2.0s stop_epoch Skipping Blocked P1/P2
# ---------------------------------------------------------------------------


def test_bounded_shutdown_and_stop_epoch_skips_overdue_hangs(tmp_path: Path) -> None:
    """Under 2 overdue hung workers (P1, P2), 4-step shutdown completes <= 3.0s and serves healthy B."""
    runtime_root = tmp_path / "rt-shutdown"
    marker_dir = tmp_path / "markers-shutdown"
    script = _write_script(tmp_path, "worker_shutdown.py", _WORKER_STUB_BODY)

    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir), "proj-p1,proj-p2"),
        worker_env=_child_env(),
        overdue_seconds=0.15,
    )
    try:
        normal_epoch = port.begin_epoch()
        port.submit(_make_observe_request("proj-p1", request_id="req-s1", tx_id="tx-s1"))
        port.submit(_make_observe_request("proj-p2", request_id="req-s2", tx_id="tx-s2"))
        _wait_for(lambda: (marker_dir / "proj-p1.ready").exists() and (marker_dir / "proj-p2.ready").exists())
        _wait_for(lambda: (port.poll(), port.health_snapshot().overdue_worker_count == 2)[1], timeout_s=2.0)

        pre = port.health_snapshot()
        assert pre.overdue_worker_count == 2
        assert pre.free_slot_count == 2
        assert pre.envelope == "degraded"
        assert set(pre.blocking_project_ids) == {ProjectId("proj-p1"), ProjectId("proj-p2")}

        t0 = time.monotonic()
        drain_events = port.drain_normal_epoch(grace_seconds=0.5)
        assert len(drain_events) == 2
        assert all(ev.authority_status is AuthorityStatus.STALE_FENCED for ev in drain_events)

        stop_epoch = port.begin_stop_epoch(budget_seconds=2.0)
        assert stop_epoch.value > normal_epoch.value

        # Non-stop operations are strictly forbidden in stop_epoch.
        with pytest.raises(ContractViolationError) as exc_obs:
            port.submit(_make_observe_request("proj-b", request_id="req-no-obs", tx_id="tx-no-obs"))
        assert exc_obs.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()

        with pytest.raises(ContractViolationError) as exc_nonstop_snap:
            port.submit(_make_stop_snapshot_request("proj-b", request_id="req-ns", tx_id="tx-ns", stop_snapshot=False))
        assert exc_nonstop_snap.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()

        # Blocked P1/P2 cannot submit stop snapshots.
        with pytest.raises(ContractViolationError) as exc_p1:
            port.submit(_make_stop_snapshot_request("proj-p1", request_id="req-p1-stop", tx_id="tx-p1-stop"))
        assert exc_p1.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()

        # Healthy B publishes its stop snapshot using remaining free slots.
        stop_req_b = _make_stop_snapshot_request("proj-b", request_id="req-b-stop", tx_id="tx-b-stop")
        port.submit(stop_req_b)
        ev_b = _poll_until_events(port, 1)[0]
        assert ev_b.authority_status is AuthorityStatus.CURRENT
        assert ev_b.effect_status is EffectStatus.COMMITTED
        assert isinstance(ev_b.payload, PublishMachineSnapshotResponsePayload)

        summary = port.end_stop_epoch()
        final_health = port.close()
        total_elapsed = time.monotonic() - t0

        assert total_elapsed <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert summary.executor_epoch == stop_epoch
        assert summary.published_projects == (ProjectId("proj-b"),)
        assert summary.failed_projects == ()
        assert set(summary.skipped_blocked_projects) == {ProjectId("proj-p1"), ProjectId("proj-p2")}
        assert summary.timed_out is False
        assert final_health.epoch_active is False
    finally:
        port.close()


def test_bounded_shutdown_with_unkillable_foreign_slots(tmp_path: Path) -> None:
    """2 unkillable FOREIGN_OCCUPIED slots stay isolated during stop_epoch while healthy B succeeds."""
    runtime_root = tmp_path / "rt-foreign-stop"
    release_dir = tmp_path / "rel-foreign-stop"
    release_dir.mkdir()
    holder_script = _write_script(
        tmp_path,
        "foreign_holder.py",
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
    script = _write_script(tmp_path, "worker_foreign_stop.py", _WORKER_STUB_BODY)

    table = SlotLockTable(runtime_root)
    rel0 = release_dir / "rel-0"
    rel1 = release_dir / "rel-1"
    p0 = _spawn_unverified_slot_holder(table, 0, holder_script, rel0, binding_key=_binding("proj-p1"))
    p1 = _spawn_unverified_slot_holder(table, 1, holder_script, rel1, binding_key=_binding("proj-p2"))

    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        port.begin_epoch()
        t0 = time.monotonic()
        port.drain_normal_epoch(grace_seconds=0.5)
        port.begin_stop_epoch(budget_seconds=2.0)

        receipt = port.submit(_make_stop_snapshot_request("proj-b", request_id="req-fb", tx_id="tx-fb"))
        assert receipt.worker_slot in (2, 3)
        ev = _poll_until_events(port, 1)[0]
        assert ev.effect_status is EffectStatus.COMMITTED

        summary = port.end_stop_epoch()
        final_health = port.close()
        total_elapsed = time.monotonic() - t0

        assert total_elapsed <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert summary.published_projects == (ProjectId("proj-b"),)
        assert set(summary.skipped_blocked_projects) == {ProjectId("proj-p1"), ProjectId("proj-p2")}
        assert final_health.foreign_occupied_slot_count == 2
        assert port.has_unfinished_work() is True
    finally:
        rel0.write_text("go", encoding="utf-8")
        rel1.write_text("go", encoding="utf-8")
        for proc in (p0, p1):
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5.0)


def test_max_idle_workers_retires_excess_idle_slots(tmp_path: Path) -> None:
    """With ``max_idle_workers=1``, 2 concurrent idle workers retire down to 1 after ``poll()``."""
    runtime_root = tmp_path / "rt-idle"
    script = _write_script(tmp_path, "worker_idle.py", _WORKER_STUB_BODY)
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
        max_idle_workers=1,
    )
    try:
        port.begin_epoch()
        port.submit(_make_observe_request("proj-a", request_id="req-ia", tx_id="tx-ia"))
        port.submit(_make_observe_request("proj-b", request_id="req-ib", tx_id="tx-ib"))
        events = _poll_until_events(port, 2)
        assert len(events) == 2
        _wait_for(
            lambda: (
                port.poll(),
                port.health_snapshot().idle_worker_count == 1 and port.health_snapshot().free_slot_count == 3,
            )[1],
            timeout_s=5.0,
        )
        snap = port.health_snapshot()
        assert snap.idle_worker_count == 1
        assert snap.free_slot_count == 3
    finally:
        port.close()


# ---------------------------------------------------------------------------
# 5. OneShotIsolatedPort --timeout & Zero Touch on Agent's 4 Slot Locks
# ---------------------------------------------------------------------------


def test_oneshot_timeout_bounds_and_leaves_agent_slots_untouched(tmp_path: Path) -> None:
    """``OneShotIsolatedPort`` enforces timeout cleanly for read-only/mutating ops without touching slot locks."""
    runtime_root = tmp_path / "rt-oneshot"
    default_port = OneShotIsolatedPort(runtime_root, runtime_id=_RUNTIME_ID)
    assert default_port.worker_module == f"{_pkg.PACKAGE_ROOT}.entry.worker"

    script = _write_script(tmp_path, "worker_oneshot_hang.py", _WORKER_STUB_BODY)
    EpochFenceStore(runtime_root).publish(Epoch(1), active=True, mode="normal")

    # Lock ALL 4 Agent worker-slot files to prove OneShotIsolatedPort ignores them completely.
    table = SlotLockTable(runtime_root)
    held_fds: list[int] = []
    for idx in range(WORKER_SLOT_CAPACITY):
        fd = table.try_acquire_free_slot(idx, initial_tag=b"")
        assert fd is not None
        held_fds.append(fd)

    try:
        shot = OneShotIsolatedPort(
            runtime_root,
            runtime_id=_RUNTIME_ID,
            worker_command_builder=_oneshot_script_builder(script, "", "*"),
            worker_env=_child_env(),
        )

        # Read-only timeout -> (CURRENT, PROVEN_NO_EFFECT, ONESHOT_TIMEOUT).
        t0 = time.monotonic()
        ev_ro = shot.execute(_make_observe_request("proj-hang"), timeout_seconds=0.8)
        elapsed_ro = time.monotonic() - t0
        assert 0.75 <= elapsed_ro <= 1.35
        assert ev_ro.authority_status is AuthorityStatus.CURRENT
        assert ev_ro.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert ev_ro.reason == IsolationReasonCode.ONESHOT_TIMEOUT.to_ref()
        assert ev_ro.worker_slot is None

        # Mutating timeout -> (CURRENT, UNKNOWN, ONESHOT_TIMEOUT).
        claim_req = _make_claim_request("proj-hang", request_id="req-ch", tx_id="tx-ch")
        token = _mint_admit_send(claim_req, epoch=Epoch(1))
        t1 = time.monotonic()
        ev_mut = shot.execute(claim_req, timeout_seconds=0.8, gate_token=token)
        elapsed_mut = time.monotonic() - t1
        assert 0.75 <= elapsed_mut <= 1.35
        assert ev_mut.authority_status is AuthorityStatus.CURRENT
        assert ev_mut.effect_status is EffectStatus.UNKNOWN
        assert ev_mut.reason == IsolationReasonCode.ONESHOT_TIMEOUT.to_ref()
        assert ev_mut.worker_slot is None

        # All 4 Agent slots remain untouched and occupied.
        for idx in range(WORKER_SLOT_CAPACITY):
            assert table.is_slot_occupied(idx) is True
    finally:
        for fd in held_fds:
            os.close(fd)

    # On a fresh runtime_root, OneShotIsolatedPort creates zero worker-slot-*.lock files.
    clean_root = tmp_path / "rt-oneshot-clean"
    clean_shot = OneShotIsolatedPort(
        clean_root,
        runtime_id=_RUNTIME_ID,
        worker_command_builder=_oneshot_script_builder(script),
        worker_env=_child_env(),
    )
    EpochFenceStore(clean_root).publish(Epoch(1), active=True, mode="normal")
    ev_clean = clean_shot.execute(_make_observe_request("proj-ok"), timeout_seconds=5.0)
    assert ev_clean.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert list((clean_root / "isolation").glob("worker-slot-*.lock")) == []


# ---------------------------------------------------------------------------
# 6. InProcessProjectPort Context Isolation & Epoch Fencing
# ---------------------------------------------------------------------------


def test_inprocess_port_isolates_contextvars() -> None:
    """Handler mutations to ``ContextVar`` must never leak into the caller context."""
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="outer")

    def leaking_observe(env, actor, fence, budget):
        marker.set("inner-mutated")
        return HandlerResult(
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(
                scope_kind=env.payload.scope_kind,
                verdict=ProofVerdict.VERIFIED,
                quiescent=True,
            ),
        )

    reg = _build_inprocess_registry()
    handlers = dict(reg.freeze().handlers)
    handlers[OperationKind.OBSERVE_SCOPE_STATE] = leaking_observe
    from qqtools.plugins.qexp.isolation.worker import FrozenHandlerRegistry

    port = InProcessProjectPort(FrozenHandlerRegistry(handlers), runtime_id=_RUNTIME_ID)
    port.begin_epoch()
    assert marker.get() == "outer"
    port.submit(_make_observe_request())
    assert marker.get() == "outer"
    ev = _poll_until_events(port, 1)[0]
    assert ev.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert port.has_unfinished_work() is False
    assert port.poll_interests() == ()
    assert port.close().epoch_active is False


def test_pooled_port_never_uses_socket_leak_or_unbounded_close(tmp_path: Path) -> None:
    """Check ``socket`` sanity and clean ``poll_interests()`` lifecycle on ``PooledWorkerPort``."""
    runtime_root = tmp_path / "rt-sanity"
    script = _write_script(tmp_path, "worker_sanity.py", _WORKER_STUB_BODY)
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        port.begin_epoch()
        assert port.poll_interests() == ()
        port.submit(_make_observe_request("proj-b"))
        interests = port.poll_interests()
        assert len(interests) == 1
        fd, mask = interests[0]
        assert fd >= 0 and mask != 0
        ev = _poll_until_events(port, 1)[0]
        assert ev.effect_status is EffectStatus.PROVEN_NO_EFFECT
    finally:
        final_snap = port.close()
        assert port.poll_interests() == ()
        assert final_snap.active_worker_count == 0
        assert final_snap.idle_worker_count == 0
        assert socket.getdefaulttimeout() is None


# ---------------------------------------------------------------------------
# 7. Gate G1.5 Closure Regressions (I-1 & I-2)
# ---------------------------------------------------------------------------


def test_warm_worker_reuse_restart_attributes_blocked_project_not_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reusing slot 0 from A -> B attributes blocked ownership to B both in-handler and during handoff."""
    script = _write_script(tmp_path, "worker_reuse_i1.py", _WORKER_STUB_BODY)

    # Part (a): B reached handler (slot_fd updated to B); even without assign.json, B is attributed.
    runtime_a = tmp_path / "rt-i1-handler"
    marker_a = tmp_path / "markers-i1-handler"
    old_port_a = PooledWorkerPort(
        runtime_a,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_a), "proj-b"),
        worker_env=_child_env(),
    )
    new_port_a = PooledWorkerPort(
        runtime_a,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_a), "proj-b"),
        worker_env=_child_env(),
    )
    try:
        old_port_a.begin_epoch()
        rec_a = old_port_a.submit(_make_observe_request("proj-a", request_id="req-a", tx_id="tx-a"))
        assert rec_a.worker_slot == 0
        ev_a = _poll_until_events(old_port_a, 1)[0]
        assert ev_a.effect_status is EffectStatus.PROVEN_NO_EFFECT

        rec_b = old_port_a.submit(_make_observe_request("proj-b", request_id="req-b", tx_id="tx-b"))
        assert rec_b.worker_slot == 0
        _wait_for(lambda: (marker_a / "proj-b.ready").exists())

        table_a = SlotLockTable(runtime_a)
        slot_tag_a = decode_slot_tag(table_a.read_slot_tag(0) or b"")
        assert slot_tag_a is not None
        assert slot_tag_a.binding_key == _binding("proj-b")
        table_a.clear_slot_assignment(0)

        monkeypatch.setattr(new_port_a._slot_table, "terminate_foreign_slot", lambda *_a, **_kw: False)
        new_port_a.begin_epoch()
        snap_a = new_port_a.health_snapshot()
        assert snap_a.capacity == WORKER_SLOT_CAPACITY
        assert snap_a.foreign_occupied_slot_count == 1
        assert snap_a.free_slot_count == 3
        assert snap_a.blocking_project_ids == (ProjectId("proj-b"),)

        new_port_a.drain_normal_epoch(grace_seconds=0.2)
        new_port_a.begin_stop_epoch(budget_seconds=1.5)
        with pytest.raises(ContractViolationError) as exc_b:
            new_port_a.submit(_make_stop_snapshot_request("proj-b", request_id="req-b-stop", tx_id="tx-b-stop"))
        assert exc_b.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()

        stop_rec_a = new_port_a.submit(
            _make_stop_snapshot_request("proj-a", request_id="req-a-stop", tx_id="tx-a-stop")
        )
        assert stop_rec_a.worker_slot in (1, 2, 3)
        ev_stop_a = _poll_until_events(new_port_a, 1)[0]
        assert ev_stop_a.effect_status is EffectStatus.COMMITTED
        summary_a = new_port_a.end_stop_epoch()
        assert summary_a.skipped_blocked_projects == (ProjectId("proj-b"),)
        assert summary_a.published_projects == (ProjectId("proj-a"),)
        assert len(new_port_a.health_snapshot().slot_states) == WORKER_SLOT_CAPACITY
    finally:
        new_port_a.close()
        old_port_a.close()

    # Part (b): Handoff interval — slot_fd still records proj-a while assign.json records proj-b.
    runtime_b = tmp_path / "rt-i1-handoff"
    release_b = tmp_path / "rel-i1-handoff"
    holder_script = _write_script(
        tmp_path,
        "holder_i1_handoff.py",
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
    table_b = SlotLockTable(runtime_b)
    slot_fd = table_b.try_acquire_free_slot(0, initial_tag=b"")
    assert slot_fd is not None
    os.set_inheritable(slot_fd, True)
    holder_proc = subprocess.Popen(
        [sys.executable, str(holder_script), str(slot_fd), str(release_b)],
        pass_fds=(slot_fd,),
        close_fds=True,
        env=_child_env(),
    )
    new_port_b = PooledWorkerPort(
        runtime_b,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        scope = current_process_scope()
        from qqtools.plugins.qexp.kernel import BootId, HostId
        from qqtools.plugins.qexp.storage.os_env import observe_process_identity

        obs = observe_process_identity(holder_proc.pid)
        assert obs.state == "present" and obs.stat is not None
        stale_tag = SlotOwnerTag(
            protocol_version=PROTOCOL_VERSION,
            phase="active",
            slot_index=0,
            executor_epoch=Epoch(1),
            owner_instance_id=_INSTANCE_ID,
            host_id=HostId(scope.host_id),
            boot_id=BootId(scope.boot_id),
            pid_ns=scope.pid_ns_inode,
            pid=holder_proc.pid,
            start_ticks=obs.stat.start_time_ticks,
            binding_key=_binding("proj-a"),
        )
        table_b.update_slot_tag(slot_fd, encode_slot_tag(stale_tag))
        os.close(slot_fd)
        slot_fd = -1

        table_b.write_slot_assignment(
            sandbox.SlotAssignmentRecord(
                protocol_version=PROTOCOL_VERSION,
                phase="assigned",
                slot_index=0,
                executor_epoch=Epoch(1),
                host_id=HostId(scope.host_id),
                boot_id=BootId(scope.boot_id),
                pid_ns=scope.pid_ns_inode,
                pid=holder_proc.pid,
                start_ticks=obs.stat.start_time_ticks,
                binding_key=_binding("proj-b"),
                request_id=RequestId("req-b-handoff"),
                tx_id=TxId("tx-b-handoff"),
            )
        )

        monkeypatch.setattr(new_port_b._slot_table, "terminate_foreign_slot", lambda *_a, **_kw: False)
        new_port_b.begin_epoch()
        snap_b = new_port_b.health_snapshot()
        assert snap_b.capacity == WORKER_SLOT_CAPACITY
        assert snap_b.foreign_occupied_slot_count == 1
        assert snap_b.free_slot_count == 3
        assert snap_b.blocking_project_ids == (ProjectId("proj-b"),)

        new_port_b.drain_normal_epoch(grace_seconds=0.2)
        new_port_b.begin_stop_epoch(budget_seconds=1.5)
        with pytest.raises(ContractViolationError) as exc_bh:
            new_port_b.submit(_make_stop_snapshot_request("proj-b", request_id="req-bh-stop", tx_id="tx-bh-stop"))
        assert exc_bh.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()

        stop_rec_ah = new_port_b.submit(
            _make_stop_snapshot_request("proj-a", request_id="req-ah-stop", tx_id="tx-ah-stop")
        )
        assert stop_rec_ah.worker_slot in (1, 2, 3)
        ev_stop_ah = _poll_until_events(new_port_b, 1)[0]
        assert ev_stop_ah.effect_status is EffectStatus.COMMITTED
        summary_b = new_port_b.end_stop_epoch()
        assert summary_b.skipped_blocked_projects == (ProjectId("proj-b"),)
        assert summary_b.published_projects == (ProjectId("proj-a"),)
        assert len(new_port_b.health_snapshot().slot_states) == WORKER_SLOT_CAPACITY
    finally:
        if slot_fd >= 0:
            os.close(slot_fd)
        release_b.write_text("go", encoding="utf-8")
        if holder_proc.poll() is None:
            holder_proc.kill()
        holder_proc.wait(timeout=5.0)
        new_port_b.close()


def test_stalled_epoch_fsync_respects_single_shutdown_deadline_and_monotonic_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stalled epoch fsync stays <= 3.0s, fails closed, and never overwrites a successor epoch."""
    script = _write_script(tmp_path, "worker_i2.py", _WORKER_STUB_BODY)

    # Part (a): Real subprocess os.fsync delay (3.1s) + 2 stuck workers.
    delay_site_dir = tmp_path / "delay_site"
    delay_site_dir.mkdir()
    (delay_site_dir / "sitecustomize.py").write_text(
        textwrap.dedent(
            """
            import os, time
            if os.environ.get("QEXP_DELAY_EPOCH_FSYNC") == "1":
                _orig_fsync = os.fsync
                def _slow_fsync(fd):
                    time.sleep(3.1)
                    return _orig_fsync(fd)
                os.fsync = _slow_fsync
            """
        ),
        encoding="utf-8",
    )
    runtime_a = tmp_path / "rt-i2-subproc"
    marker_a = tmp_path / "markers-i2-subproc"
    port_a = PooledWorkerPort(
        runtime_a,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_a), "proj-p1,proj-p2"),
        worker_env=_child_env(),
        overdue_seconds=0.1,
    )
    try:
        port_a.begin_epoch()
        port_a.submit(_make_observe_request("proj-p1", request_id="req-i2-1", tx_id="tx-i2-1"))
        port_a.submit(_make_observe_request("proj-p2", request_id="req-i2-2", tx_id="tx-i2-2"))
        _wait_for(lambda: (marker_a / "proj-p1.ready").exists() and (marker_a / "proj-p2.ready").exists())

        monkeypatch.setenv("QEXP_DELAY_EPOCH_FSYNC", "1")
        monkeypatch.setenv("PYTHONPATH", f"{delay_site_dir}{os.pathsep}{SRC_ROOT}")
        t0 = time.monotonic()
        port_a.drain_normal_epoch(grace_seconds=0.5)
        port_a.begin_stop_epoch(budget_seconds=2.0)
        with pytest.raises(ContractViolationError) as exc_unconf:
            port_a.submit(_make_stop_snapshot_request("proj-b", request_id="req-i2-b", tx_id="tx-i2-b"))
        assert exc_unconf.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        summary_a = port_a.end_stop_epoch()
        final_a = port_a.close()
        elapsed_a = time.monotonic() - t0

        assert elapsed_a <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert summary_a.published_projects == ()
        assert summary_a.timed_out is True
        assert final_a.epoch_active is False
    finally:
        monkeypatch.delenv("QEXP_DELAY_EPOCH_FSYNC", raising=False)
        port_a.close()

    # Part (b): drain confirms, then begin_stop_epoch runner stalls until timeout -> fail closed <= 3.0s.
    runtime_b = tmp_path / "rt-i2-runner"
    marker_b = tmp_path / "markers-i2-runner"
    store_b = EpochFenceStore(runtime_b)
    calls: list[tuple[int, bool, str, float]] = []

    def _runner(epoch: Epoch, active: bool, mode: str, timeout_s: float):
        calls.append((epoch.value, active, mode, timeout_s))
        if mode == "normal" and not active:
            return store_b.publish(epoch, active=active, mode=mode)
        time.sleep(min(timeout_s, 0.25))
        return None

    port_b = PooledWorkerPort(
        runtime_b,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_b), "proj-p1"),
        worker_env=_child_env(),
        epoch_publish_runner=_runner,
    )
    try:
        port_b.begin_epoch()
        port_b.submit(_make_observe_request("proj-p1", request_id="req-r-1", tx_id="tx-r-1"))
        _wait_for(lambda: (marker_b / "proj-p1.ready").exists())
        t1 = time.monotonic()
        port_b.drain_normal_epoch(grace_seconds=0.5)
        port_b.begin_stop_epoch(budget_seconds=2.0)
        with pytest.raises(ContractViolationError) as exc_stop_unconf:
            port_b.submit(_make_stop_snapshot_request("proj-b", request_id="req-r-b", tx_id="tx-r-b"))
        assert exc_stop_unconf.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        summary_b = port_b.end_stop_epoch()
        final_b = port_b.close()
        elapsed_b = time.monotonic() - t1

        assert elapsed_b <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert summary_b.published_projects == ()
        assert summary_b.timed_out is True
        assert final_b.epoch_active is False
        assert any(mode == "stop_epoch" and active for _, active, mode, _ in calls)
    finally:
        port_b.close()

    # Part (c): Late stalled E1 publish waking up after successor E2 MUST NOT overwrite E2.
    runtime_c = tmp_path / "rt-i2-monotonic"
    store_c = EpochFenceStore(runtime_c)
    store_c.publish(Epoch(1), active=True, mode="normal")

    orig_fsync = os.fsync
    injected = {"done": False}

    def _interleave_e2_on_first_fsync(fd: int) -> None:
        orig_fsync(fd)
        if not injected["done"]:
            injected["done"] = True
            os.fsync = orig_fsync
            store_c.publish(Epoch(2), active=True, mode="normal")

    monkeypatch.setattr(os, "fsync", _interleave_e2_on_first_fsync)
    with pytest.raises(MutationFenceError):
        store_c.publish(Epoch(1), active=False, mode="normal")
    monkeypatch.setattr(os, "fsync", orig_fsync)

    after_c = store_c.read()
    assert after_c is not None
    assert after_c.executor_epoch == Epoch(2)
    assert after_c.active is True
    assert after_c.mode == "normal"

    # Same-epoch phase progression is also strictly monotonic: stop_epoch+inactive refuses stop_epoch+active.
    store_c.publish(Epoch(2), active=False, mode="stop_epoch")
    with pytest.raises(MutationFenceError):
        store_c.publish(Epoch(2), active=True, mode="stop_epoch")
    with pytest.raises(MutationFenceError):
        store_c.publish(Epoch(2), active=False, mode="normal")
    assert store_c.read() is not None
    assert store_c.read().mode == "stop_epoch"
    assert store_c.read().active is False


def test_i1_pause_during_tag_rewrite_and_idle_clear_excludes_b_serves_a(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce Astra I-1: empty slot_fd, active.json handoff pause, idle-clear pause, and unknown owner."""
    from qqtools.plugins.qexp.kernel import BootId, HostId
    from qqtools.plugins.qexp.storage.os_env import observe_process_identity

    script = _write_script(tmp_path, "worker_i1_r2.py", _WORKER_STUB_BODY)
    holder_script = _write_script(
        tmp_path,
        "holder_i1_r2.py",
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

    # Part (a): Complete proj-a on slot 0, pause slot 0 worker before active.json update for proj-b,
    # AND simulate an empty slot_fd file — replacement controller must still exclude proj-b and serve proj-a.
    runtime_a = tmp_path / "rt-i1r2-pause-active"
    marker_a = tmp_path / "markers-i1r2-pause-active"
    old_port_a = PooledWorkerPort(
        runtime_a,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_a), "proj-b"),
        worker_env=_child_env(),
    )
    new_port_a = PooledWorkerPort(
        runtime_a,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_a), "proj-b"),
        worker_env=_child_env(),
    )
    try:
        old_port_a.begin_epoch()
        rec_a = old_port_a.submit(_make_observe_request("proj-a", request_id="req-ia", tx_id="tx-ia"))
        assert rec_a.worker_slot == 0
        _poll_until_events(old_port_a, 1)

        rec_b = old_port_a.submit(_make_observe_request("proj-b", request_id="req-ib", tx_id="tx-ib"))
        assert rec_b.worker_slot == 0
        _wait_for(lambda: (marker_a / "proj-b.ready").exists())

        # Truncate slot 0 lock file to simulate empty tag window while assign.json / active.json identify proj-b.
        slot_lock_path = runtime_a / "isolation" / "worker-slot-0.lock"
        fd = os.open(slot_lock_path, os.O_RDWR)
        try:
            os.ftruncate(fd, 0)
        finally:
            os.close(fd)

        monkeypatch.setattr(new_port_a._slot_table, "terminate_foreign_slot", lambda *_a, **_kw: False)
        new_port_a.begin_epoch()
        snap_a = new_port_a.health_snapshot()
        assert snap_a.capacity == WORKER_SLOT_CAPACITY
        assert snap_a.foreign_occupied_slot_count == 1
        assert snap_a.blocking_project_ids == (ProjectId("proj-b"),)

        new_port_a.drain_normal_epoch(grace_seconds=0.2)
        new_port_a.begin_stop_epoch(budget_seconds=1.5)
        with pytest.raises(ContractViolationError) as exc_b:
            new_port_a.submit(_make_stop_snapshot_request("proj-b", request_id="req-ib-stop", tx_id="tx-ib-stop"))
        assert exc_b.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()

        stop_rec_a = new_port_a.submit(
            _make_stop_snapshot_request("proj-a", request_id="req-ia-stop", tx_id="tx-ia-stop")
        )
        assert stop_rec_a.worker_slot in (1, 2, 3)
        ev_a = _poll_until_events(new_port_a, 1)[0]
        assert ev_a.effect_status is EffectStatus.COMMITTED
        summary_a = new_port_a.end_stop_epoch()
        assert summary_a.skipped_blocked_projects == (ProjectId("proj-b"),)
        assert summary_a.published_projects == (ProjectId("proj-a"),)
        assert len(new_port_a.health_snapshot().slot_states) == WORKER_SLOT_CAPACITY
    finally:
        new_port_a.close()
        old_port_a.close()

    # Part (b): Pause during idle-clear transition (active.json still active(proj-b) while assign.json is idle).
    runtime_b = tmp_path / "rt-i1r2-idle-clear"
    release_b = tmp_path / "rel-i1r2-idle-clear"
    table_b = SlotLockTable(runtime_b)
    slot_fd_b = table_b.try_acquire_free_slot(0, initial_tag=b"")
    assert slot_fd_b is not None
    os.set_inheritable(slot_fd_b, True)
    proc_b = subprocess.Popen(
        [sys.executable, str(holder_script), str(slot_fd_b), str(release_b)],
        pass_fds=(slot_fd_b,),
        close_fds=True,
        env=_child_env(),
    )
    new_port_b = PooledWorkerPort(
        runtime_b,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        scope = current_process_scope()
        obs_b = observe_process_identity(proc_b.pid)
        assert obs_b.state == "present" and obs_b.stat is not None
        base_tag = SlotOwnerTag(
            protocol_version=PROTOCOL_VERSION,
            phase="active",
            slot_index=0,
            executor_epoch=Epoch(1),
            owner_instance_id=_INSTANCE_ID,
            host_id=HostId(scope.host_id),
            boot_id=BootId(scope.boot_id),
            pid_ns=scope.pid_ns_inode,
            pid=proc_b.pid,
            start_ticks=obs_b.stat.start_time_ticks,
            binding_key=_binding("proj-a"),
        )
        table_b.update_slot_tag(slot_fd_b, encode_slot_tag(base_tag))
        os.close(slot_fd_b)
        slot_fd_b = -1

        table_b.write_slot_active(
            sandbox.SlotActiveRecord(
                protocol_version=PROTOCOL_VERSION,
                phase="active",
                slot_index=0,
                executor_epoch=Epoch(1),
                host_id=HostId(scope.host_id),
                boot_id=BootId(scope.boot_id),
                pid_ns=scope.pid_ns_inode,
                pid=proc_b.pid,
                start_ticks=obs_b.stat.start_time_ticks,
                owner_instance_id=_INSTANCE_ID,
                binding_key=_binding("proj-b"),
                request_id=RequestId("req-b-ic"),
                tx_id=TxId("tx-b-ic"),
            )
        )
        table_b.write_slot_assignment(
            sandbox.SlotAssignmentRecord(
                protocol_version=PROTOCOL_VERSION,
                phase="idle",
                slot_index=0,
                executor_epoch=Epoch(1),
                host_id=HostId(scope.host_id),
                boot_id=BootId(scope.boot_id),
                pid_ns=scope.pid_ns_inode,
                pid=proc_b.pid,
                start_ticks=obs_b.stat.start_time_ticks,
                binding_key=None,
                request_id=None,
                tx_id=None,
            )
        )
        monkeypatch.setattr(new_port_b._slot_table, "terminate_foreign_slot", lambda *_a, **_kw: False)
        new_port_b.begin_epoch()
        snap_b = new_port_b.health_snapshot()
        assert snap_b.blocking_project_ids == (ProjectId("proj-b"),)
        new_port_b.drain_normal_epoch(grace_seconds=0.2)
        new_port_b.begin_stop_epoch(budget_seconds=1.5)
        with pytest.raises(ContractViolationError) as exc_bic:
            new_port_b.submit(_make_stop_snapshot_request("proj-b", request_id="req-bic-stop", tx_id="tx-bic-stop"))
        assert exc_bic.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()
        stop_rec_aic = new_port_b.submit(
            _make_stop_snapshot_request("proj-a", request_id="req-aic-stop", tx_id="tx-aic-stop")
        )
        assert stop_rec_aic.worker_slot in (1, 2, 3)
        ev_aic = _poll_until_events(new_port_b, 1)[0]
        assert ev_aic.effect_status is EffectStatus.COMMITTED
        summary_b = new_port_b.end_stop_epoch()
        assert summary_b.skipped_blocked_projects == (ProjectId("proj-b"),)
        assert summary_b.published_projects == (ProjectId("proj-a"),)
    finally:
        if slot_fd_b >= 0:
            os.close(slot_fd_b)
        release_b.write_text("go", encoding="utf-8")
        if proc_b.poll() is None:
            proc_b.kill()
        proc_b.wait(timeout=5.0)
        new_port_b.close()

    # Part (c): Completely unidentifiable foreign occupant (empty slot_fd, no active/assign) fails closed in stop_epoch.
    runtime_c = tmp_path / "rt-i1r2-unknown"
    release_c = tmp_path / "rel-i1r2-unknown"
    table_c = SlotLockTable(runtime_c)
    slot_fd_c = table_c.try_acquire_free_slot(0, initial_tag=b"")
    assert slot_fd_c is not None
    os.set_inheritable(slot_fd_c, True)
    proc_c = subprocess.Popen(
        [sys.executable, str(holder_script), str(slot_fd_c), str(release_c)],
        pass_fds=(slot_fd_c,),
        close_fds=True,
        env=_child_env(),
    )
    os.close(slot_fd_c)
    new_port_c = PooledWorkerPort(
        runtime_c,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        new_port_c.begin_epoch()
        new_port_c.drain_normal_epoch(grace_seconds=0.2)
        new_port_c.begin_stop_epoch(budget_seconds=1.0)
        with pytest.raises(ContractViolationError) as exc_unk:
            new_port_c.submit(_make_stop_snapshot_request("proj-b", request_id="req-unk-stop", tx_id="tx-unk-stop"))
        assert exc_unk.value.reason == IsolationReasonCode.POOL_SATURATED.to_ref()
        summary_c = new_port_c.end_stop_epoch()
        assert summary_c.published_projects == ()
        assert summary_c.timed_out is True
    finally:
        release_c.write_text("go", encoding="utf-8")
        if proc_c.poll() is None:
            proc_c.kill()
        proc_c.wait(timeout=5.0)
        new_port_c.close()


def test_i2a_stalled_assignment_and_idle_writes_and_epoch_read_stay_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce Astra I-2a: assign.json dispatch/idle fsync and epoch read stay <= 3.0s and never flush late."""
    marker_dir = tmp_path / "markers-i2a"
    script = _write_script(tmp_path, "worker_i2a.py", _WORKER_STUB_BODY)

    # sitecustomize that delays os.fsync on .assign.json by 3.1s (optionally only once via flag file).
    delay_site = tmp_path / "delay_assign_site"
    delay_site.mkdir()
    once_flag = tmp_path / "delayed_once.flag"
    (delay_site / "sitecustomize.py").write_text(
        textwrap.dedent(
            """
            import os, time
            from pathlib import Path
            if os.environ.get("QEXP_DELAY_ASSIGN_FSYNC") == "1":
                _orig_fsync = os.fsync
                _once_flag = os.environ.get("QEXP_DELAY_ASSIGN_ONCE_FLAG")
                def _slow_fsync(fd):
                    try:
                        target = os.readlink(f"/proc/self/fd/{fd}")
                    except OSError:
                        target = ""
                    if "assign.json" in target or ".worker-slot-" in target:
                        if _once_flag:
                            if not Path(_once_flag).exists():
                                Path(_once_flag).write_text("1", encoding="utf-8")
                                time.sleep(3.1)
                        else:
                            time.sleep(3.1)
                    return _orig_fsync(fd)
                os.fsync = _slow_fsync
            """
        ),
        encoding="utf-8",
    )

    # Part (a): Delay assign.json fsync on stop-snapshot dispatch -> bounded <= 3.0s, frame never flushed.
    runtime_a = tmp_path / "rt-i2a-dispatch"
    port_a = PooledWorkerPort(
        runtime_a,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir), "proj-b"),
        worker_env=_child_env(),
    )
    try:
        port_a.begin_epoch()
        monkeypatch.setenv("QEXP_DELAY_ASSIGN_FSYNC", "1")
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_ONCE_FLAG", raising=False)
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        t0 = time.monotonic()
        port_a.drain_normal_epoch(grace_seconds=0.5)
        port_a.begin_stop_epoch(budget_seconds=2.0)
        with pytest.raises(ContractViolationError) as exc_disp:
            port_a.submit(_make_stop_snapshot_request("proj-b", request_id="req-i2a-b", tx_id="tx-i2a-b"))
        assert exc_disp.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        summary_a = port_a.end_stop_epoch()
        final_a = port_a.close()
        elapsed_a = time.monotonic() - t0
        assert elapsed_a <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert summary_a.published_projects == ()
        assert summary_a.timed_out is True
        assert final_a.epoch_active is False
        assert not (marker_dir / "proj-b.ready").exists()
    finally:
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_FSYNC", raising=False)
        port_a.close()

    # Part (a2): Short request deadline on stalled first assign.json leaves unrelated proj-c able to commit.
    runtime_a2 = tmp_path / "rt-i2a-unrelated"
    port_a2 = PooledWorkerPort(
        runtime_a2,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        port_a2.begin_epoch()
        monkeypatch.setenv("QEXP_DELAY_ASSIGN_FSYNC", "1")
        monkeypatch.setenv("QEXP_DELAY_ASSIGN_ONCE_FLAG", str(once_flag))
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        t1 = time.monotonic()
        port_a2.drain_normal_epoch(grace_seconds=0.2)
        port_a2.begin_stop_epoch(budget_seconds=2.0)
        base_b = _make_stop_snapshot_request("proj-b", request_id="req-i2a2-b", tx_id="tx-i2a2-b")
        short_b = PortRequest(
            request_id=base_b.request_id,
            tx_id=base_b.tx_id,
            operation_kind=base_b.operation_kind,
            binding_key=base_b.binding_key,
            canonical_shared_root=base_b.canonical_shared_root,
            registry_revision=base_b.registry_revision,
            delegator_principal=base_b.delegator_principal,
            actor_capabilities=base_b.actor_capabilities,
            binding_enabled=base_b.binding_enabled,
            source_revisions=base_b.source_revisions,
            payload=base_b.payload,
            deadline_mono=time.monotonic() + 0.3,
        )
        with pytest.raises(ContractViolationError):
            port_a2.submit(short_b)
        port_a2.submit(_make_stop_snapshot_request("proj-c", request_id="req-i2a2-c", tx_id="tx-i2a2-c"))
        ev_c = _poll_until_events(port_a2, 1)[0]
        assert ev_c.effect_status is EffectStatus.COMMITTED
        summary_a2 = port_a2.end_stop_epoch()
        port_a2.close()
        assert (time.monotonic() - t1) <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert summary_a2.published_projects == (ProjectId("proj-c"),)
        assert summary_a2.failed_projects == (ProjectId("proj-b"),)
    finally:
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_FSYNC", raising=False)
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_ONCE_FLAG", raising=False)
        port_a2.close()

    # Part (b): Delay assign.json fsync on warm-idle transition during stop_epoch poll() -> bounded <= 3.0s.
    runtime_b = tmp_path / "rt-i2a-idle"
    port_b = PooledWorkerPort(
        runtime_b,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        port_b.begin_epoch()
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_FSYNC", raising=False)
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_ONCE_FLAG", raising=False)
        t2 = time.monotonic()
        port_b.drain_normal_epoch(grace_seconds=0.2)
        port_b.begin_stop_epoch(budget_seconds=2.0)
        port_b.submit(_make_stop_snapshot_request("proj-c", request_id="req-i2ab-c", tx_id="tx-i2ab-c"))
        monkeypatch.setenv("QEXP_DELAY_ASSIGN_FSYNC", "1")
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        ev_idle = _poll_until_events(port_b, 1, timeout_s=3.0)[0]
        assert ev_idle.effect_status is EffectStatus.COMMITTED
        port_b.end_stop_epoch()
        port_b.close()
        assert (time.monotonic() - t2) <= SHUTDOWN_TOTAL_BUDGET_SECONDS
    finally:
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_FSYNC", raising=False)
        port_b.close()

    # Part (c): Stalled synchronous EpochFenceStore.read() in begin_stop_epoch stays bounded <= 3.0s and fails closed.
    runtime_c = tmp_path / "rt-i2a-read"
    port_c = PooledWorkerPort(
        runtime_c,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    try:
        port_c.begin_epoch()
        orig_read_bounded = port_c._epoch_store.read_bounded

        def _slow_read_bounded(*, deadline_mono: float):
            time.sleep(max(0.0, deadline_mono - time.monotonic()))
            return orig_read_bounded(deadline_mono=time.monotonic() - 1.0)

        monkeypatch.setattr(port_c._epoch_store, "read_bounded", _slow_read_bounded)
        t3 = time.monotonic()
        port_c.drain_normal_epoch(grace_seconds=0.2)
        port_c.begin_stop_epoch(budget_seconds=0.4)
        with pytest.raises(ContractViolationError) as exc_rb:
            port_c.submit(_make_stop_snapshot_request("proj-c", request_id="req-i2ac-c", tx_id="tx-i2ac-c"))
        assert exc_rb.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        summary_c = port_c.end_stop_epoch()
        port_c.close()
        assert (time.monotonic() - t3) <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert summary_c.timed_out is True
    finally:
        port_c.close()


def test_i2b_cross_process_epoch_replace_after_comparison_never_regresses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce Astra I-2b: concurrent subprocess winning after final comparison is never overwritten."""
    orig_replace = os.replace

    # Case 1: Lower epoch (E1 normal inactive paused at os.replace while subprocess publishes E2 normal active).
    runtime_1 = tmp_path / "rt-i2b-epoch"
    store_1 = EpochFenceStore(runtime_1)
    store_1.publish(Epoch(1), active=True, mode="normal")
    seen_1 = {"done": False, "subproc_confirmed": False, "mid_read": None}

    def _replace_race_epoch(src: Any, dst: Any, **kwargs: Any) -> None:
        if not seen_1["done"] and os.fsdecode(dst).endswith("epoch.json"):
            seen_1["done"] = True
            os.replace = orig_replace
            rec, confirmed = store_1.publish_bounded(
                Epoch(2),
                active=True,
                mode="normal",
                deadline_mono=time.monotonic() + 5.0,
            )
            seen_1["subproc_confirmed"] = confirmed and rec is not None and rec.executor_epoch == Epoch(2)
            seen_1["mid_read"] = store_1.read()
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", _replace_race_epoch)
    with pytest.raises(MutationFenceError):
        store_1.publish(Epoch(1), active=False, mode="normal")
    monkeypatch.setattr(os, "replace", orig_replace)

    assert seen_1["subproc_confirmed"] is True
    assert seen_1["mid_read"] is not None
    assert seen_1["mid_read"].executor_epoch == Epoch(2)
    assert seen_1["mid_read"].active is True
    after_1 = store_1.read()
    assert after_1 is not None
    assert after_1.executor_epoch == Epoch(2)
    assert after_1.mode == "normal"
    assert after_1.active is True

    # Case 2: Lower phase of same epoch (E2 stop_epoch active paused while subprocess publishes E2 stop_epoch inactive).
    runtime_2 = tmp_path / "rt-i2b-phase"
    store_2 = EpochFenceStore(runtime_2)
    store_2.publish(Epoch(2), active=False, mode="normal")
    seen_2 = {"done": False, "subproc_confirmed": False}

    def _replace_race_phase(src: Any, dst: Any, **kwargs: Any) -> None:
        if not seen_2["done"] and os.fsdecode(dst).endswith("epoch.json"):
            seen_2["done"] = True
            os.replace = orig_replace
            _, confirmed = store_2.publish_bounded(
                Epoch(2),
                active=False,
                mode="stop_epoch",
                deadline_mono=time.monotonic() + 5.0,
            )
            seen_2["subproc_confirmed"] = confirmed
        return orig_replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", _replace_race_phase)
    with pytest.raises(MutationFenceError):
        store_2.publish(Epoch(2), active=True, mode="stop_epoch")
    monkeypatch.setattr(os, "replace", orig_replace)

    assert seen_2["subproc_confirmed"] is True
    after_2 = store_2.read()
    assert after_2 is not None
    assert after_2.executor_epoch == Epoch(2)
    assert after_2.mode == "stop_epoch"
    assert after_2.active is False


def test_i2c_isolated_final_deactivation_failure_reports_timeout_and_retries_on_close(tmp_path: Path) -> None:
    """Reproduce Astra I-2c: isolated stop_epoch active=False failure sets timed_out and retries in close()."""
    # Variant 1: Both end_stop_epoch and close retry fail -> timed_out=True, envelope="unknown", disk still active.
    runtime_fail = tmp_path / "rt-i2c-fail"
    store_fail = EpochFenceStore(runtime_fail)
    calls_fail: list[tuple[int, bool, str]] = []

    def _runner_always_fail_last(epoch: Epoch, active: bool, mode: str, _timeout_s: float):
        calls_fail.append((epoch.value, active, mode))
        if mode == "stop_epoch" and not active:
            return None
        return store_fail.publish(epoch, active=active, mode=mode)

    port_fail = PooledWorkerPort(
        runtime_fail,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        epoch_publish_runner=_runner_always_fail_last,
    )
    port_fail.begin_epoch()
    port_fail.drain_normal_epoch(grace_seconds=0.2)
    stop_ep_1 = port_fail.begin_stop_epoch(budget_seconds=1.0)
    summary_1 = port_fail.end_stop_epoch()
    assert summary_1.timed_out is True
    with pytest.raises(ContractViolationError) as exc_after_end:
        port_fail.submit(_make_stop_snapshot_request("proj-b", request_id="req-i2c-late", tx_id="tx-i2c-late"))
    assert exc_after_end.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
    final_1 = port_fail.close()
    assert calls_fail.count((stop_ep_1.value, False, "stop_epoch")) == 2
    assert final_1.epoch_active is False
    assert final_1.envelope == "unknown"
    assert port_fail.final_fence_confirmed is False
    on_disk_1 = store_fail.read()
    assert on_disk_1 is not None and on_disk_1.mode == "stop_epoch" and on_disk_1.active is True

    # Variant 2: end_stop_epoch fails once, close retry succeeds -> timed_out=True, then healthy confirmed inactive.
    runtime_ok = tmp_path / "rt-i2c-retry-ok"
    store_ok = EpochFenceStore(runtime_ok)
    calls_ok: list[tuple[int, bool, str]] = []
    failed_once = {"done": False}

    def _runner_fail_once(epoch: Epoch, active: bool, mode: str, _timeout_s: float):
        calls_ok.append((epoch.value, active, mode))
        if mode == "stop_epoch" and not active and not failed_once["done"]:
            failed_once["done"] = True
            return None
        return store_ok.publish(epoch, active=active, mode=mode)

    port_ok = PooledWorkerPort(
        runtime_ok,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        epoch_publish_runner=_runner_fail_once,
    )
    port_ok.begin_epoch()
    port_ok.drain_normal_epoch(grace_seconds=0.2)
    stop_ep_2 = port_ok.begin_stop_epoch(budget_seconds=1.0)
    summary_2 = port_ok.end_stop_epoch()
    assert summary_2.timed_out is True
    assert port_ok.final_fence_confirmed is False
    final_2 = port_ok.close()
    assert calls_ok.count((stop_ep_2.value, False, "stop_epoch")) == 2
    assert final_2.epoch_active is False
    assert final_2.envelope == "healthy"
    assert port_ok.final_fence_confirmed is True
    on_disk_2 = store_ok.read()
    assert on_disk_2 is not None and on_disk_2.mode == "stop_epoch" and on_disk_2.active is False


def test_i2a_cold_slot_lease_creation_bounded_under_fsync_stall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce Astra R3 P0 I-2a: cold slot lock creation never stalls shutdown past 3.0s."""
    script = _write_script(tmp_path, "worker_i2a_cold.py", _WORKER_STUB_BODY)
    holder_script = _write_script(
        tmp_path,
        "holder_i2a_cold.py",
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
    delay_site = tmp_path / "delay_iso_site"
    delay_site.mkdir()
    (delay_site / "sitecustomize.py").write_text(
        textwrap.dedent(
            """
            import os, time
            from pathlib import Path
            if os.environ.get("QEXP_DELAY_ISOLATION_FSYNC") == "1":
                _orig_fsync = os.fsync
                _flag = os.environ.get("QEXP_DELAY_ISOLATION_FLAG")
                def _slow_fsync(fd):
                    try:
                        target = os.readlink(f"/proc/self/fd/{fd}")
                    except OSError:
                        target = ""
                    if target.endswith("/isolation"):
                        if _flag:
                            Path(_flag).write_text(target, encoding="utf-8")
                        time.sleep(3.1)
                    return _orig_fsync(fd)
                os.fsync = _slow_fsync
            """
        ),
        encoding="utf-8",
    )

    # Part (a): Untouched fresh runtime — begin_epoch() pre-creates all 4 slot lock files so stop_epoch
    # never calls fsync(isolation/) even when parent fsync on isolation/ would stall for 3.1s.
    runtime_a = tmp_path / "rt-i2a-cold-precreated"
    port_a = PooledWorkerPort(
        runtime_a,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script),
        worker_env=_child_env(),
    )
    orig_fsync = os.fsync
    parent_stalled_a: list[str] = []
    try:
        port_a.begin_epoch()
        for idx in range(WORKER_SLOT_CAPACITY):
            lock_path = runtime_a / "isolation" / f"worker-slot-{idx}.lock"
            assert lock_path.exists()
            assert (lock_path.stat().st_mode & 0o777) == 0o600

        def _stall_parent_a(fd: int) -> None:
            try:
                target = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                target = ""
            if target.endswith("/isolation"):
                parent_stalled_a.append(target)
                monkeypatch.setattr(os, "fsync", orig_fsync)
                time.sleep(3.1)
            orig_fsync(fd)

        t0 = time.monotonic()
        port_a.drain_normal_epoch(grace_seconds=0.5)
        port_a.begin_stop_epoch(budget_seconds=2.0)
        monkeypatch.setattr(os, "fsync", _stall_parent_a)
        port_a.submit(_make_stop_snapshot_request("proj-b", request_id="req-cold-a", tx_id="tx-cold-a"))
        ev_a = _poll_until_events(port_a, 1)[0]
        summary_a = port_a.end_stop_epoch()
        final_a = port_a.close()
        elapsed_a = time.monotonic() - t0
        assert parent_stalled_a == []
        assert ev_a.effect_status is EffectStatus.COMMITTED
        assert summary_a.published_projects == (ProjectId("proj-b"),)
        assert summary_a.timed_out is False
        assert final_a.epoch_active is False
        assert elapsed_a <= SHUTDOWN_TOTAL_BUDGET_SECONDS
    finally:
        monkeypatch.setattr(os, "fsync", orig_fsync)
        port_a.close()

    # Part (b): Untouched fresh runtime with cold slot 0 deleted right before shutdown — bounded subprocess
    # helper absorbs the 3.1s isolation/ fsync stall and fails closed within <= 3.0s with zero leaked lease.
    runtime_b = tmp_path / "rt-i2a-cold-deleted"
    marker_b = tmp_path / "markers-i2a-cold-deleted"
    helper_flag_b = tmp_path / "iso_stall_b.flag"
    port_b = PooledWorkerPort(
        runtime_b,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_b), "proj-b"),
        worker_env=_child_env(),
    )
    parent_stalled_b: list[str] = []
    try:
        port_b.begin_epoch()
        (runtime_b / "isolation" / "worker-slot-0.lock").unlink()

        def _stall_parent_b(fd: int) -> None:
            try:
                target = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                target = ""
            if target.endswith("/isolation"):
                parent_stalled_b.append(target)
                monkeypatch.setattr(os, "fsync", orig_fsync)
                time.sleep(3.1)
            orig_fsync(fd)

        t1 = time.monotonic()
        port_b.drain_normal_epoch(grace_seconds=0.5)
        port_b.begin_stop_epoch(budget_seconds=2.0)
        monkeypatch.setattr(os, "fsync", _stall_parent_b)
        monkeypatch.setenv("QEXP_DELAY_ISOLATION_FSYNC", "1")
        monkeypatch.setenv("QEXP_DELAY_ISOLATION_FLAG", str(helper_flag_b))
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        with pytest.raises(ContractViolationError) as exc_b:
            port_b.submit(_make_stop_snapshot_request("proj-b", request_id="req-cold-b", tx_id="tx-cold-b"))
        assert exc_b.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        summary_b = port_b.end_stop_epoch()
        final_b = port_b.close()
        elapsed_b = time.monotonic() - t1

        assert parent_stalled_b == []
        assert helper_flag_b.exists()
        assert elapsed_b <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert not (marker_b / "proj-b.ready").exists()
        assert summary_b.published_projects == ()
        assert summary_b.failed_projects == (ProjectId("proj-b"),)
        assert summary_b.timed_out is True
        assert final_b.slot_states[0].state == SlotState.FREE.value
        assert final_b.epoch_active is False
        assert final_b.envelope == "unknown"
        assert port_b.final_fence_confirmed is False
        # Do not assert on_disk_b.active is True: the marker may be visible in page cache
        # before the stalled os.fsync(isolation/) is killed, and the controller must still
        # refuse to claim final_fence_confirmed without durability acknowledgement.
        assert EpochFenceStore(runtime_b).read() is not None
    finally:
        monkeypatch.setattr(os, "fsync", orig_fsync)
        monkeypatch.delenv("QEXP_DELAY_ISOLATION_FSYNC", raising=False)
        monkeypatch.delenv("QEXP_DELAY_ISOLATION_FLAG", raising=False)
        port_b.close()

    # Part (c): Partially populated pool — slot 0 occupied by foreign proj-p1 (inode preserved),
    # cold slot 1 missing and needed during stop_epoch with real 3.1s isolation/ fsync stall.
    from qqtools.plugins.qexp.kernel import BootId, HostId
    from qqtools.plugins.qexp.storage.os_env import observe_process_identity

    runtime_c = tmp_path / "rt-i2a-cold-partial"
    marker_c = tmp_path / "markers-i2a-cold-partial"
    release_c = tmp_path / "rel-i2a-cold-partial"
    helper_flag_c = tmp_path / "iso_stall_c.flag"
    table_c = SlotLockTable(runtime_c)
    slot_fd_c = table_c.try_acquire_free_slot(0, initial_tag=b"")
    assert slot_fd_c is not None
    slot0_ino_before = os.fstat(slot_fd_c).st_ino
    os.set_inheritable(slot_fd_c, True)
    proc_c = subprocess.Popen(
        [sys.executable, str(holder_script), str(slot_fd_c), str(release_c)],
        pass_fds=(slot_fd_c,),
        close_fds=True,
        env=_child_env(),
    )
    port_c = PooledWorkerPort(
        runtime_c,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_c), "proj-b"),
        worker_env=_child_env(),
    )
    parent_stalled_c: list[str] = []
    try:
        scope = current_process_scope()
        obs_c = observe_process_identity(proc_c.pid)
        assert obs_c.state == "present" and obs_c.stat is not None
        tag_c = SlotOwnerTag(
            protocol_version=PROTOCOL_VERSION,
            phase="active",
            slot_index=0,
            executor_epoch=Epoch(1),
            owner_instance_id=_INSTANCE_ID,
            host_id=HostId(scope.host_id),
            boot_id=BootId(scope.boot_id),
            pid_ns=scope.pid_ns_inode,
            pid=proc_c.pid,
            start_ticks=obs_c.stat.start_time_ticks,
            binding_key=_binding("proj-p1"),
        )
        table_c.update_slot_tag(slot_fd_c, encode_slot_tag(tag_c))
        os.close(slot_fd_c)
        slot_fd_c = -1

        monkeypatch.setattr(port_c._slot_table, "terminate_foreign_slot", lambda *_a, **_kw: False)
        port_c.begin_epoch()
        (runtime_c / "isolation" / "worker-slot-1.lock").unlink()

        def _stall_parent_c(fd: int) -> None:
            try:
                target = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                target = ""
            if target.endswith("/isolation"):
                parent_stalled_c.append(target)
                monkeypatch.setattr(os, "fsync", orig_fsync)
                time.sleep(3.1)
            orig_fsync(fd)

        t2 = time.monotonic()
        port_c.drain_normal_epoch(grace_seconds=0.2)
        port_c.begin_stop_epoch(budget_seconds=2.0)
        monkeypatch.setattr(os, "fsync", _stall_parent_c)
        monkeypatch.setenv("QEXP_DELAY_ISOLATION_FSYNC", "1")
        monkeypatch.setenv("QEXP_DELAY_ISOLATION_FLAG", str(helper_flag_c))
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        with pytest.raises(ContractViolationError) as exc_c:
            port_c.submit(_make_stop_snapshot_request("proj-b", request_id="req-cold-c", tx_id="tx-cold-c"))
        assert exc_c.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        monkeypatch.delenv("QEXP_DELAY_ISOLATION_FSYNC", raising=False)
        summary_c = port_c.end_stop_epoch()
        final_c = port_c.close()
        elapsed_c = time.monotonic() - t2

        assert parent_stalled_c == []
        assert helper_flag_c.exists()
        assert elapsed_c <= SHUTDOWN_TOTAL_BUDGET_SECONDS
        assert not (marker_c / "proj-b.ready").exists()
        assert summary_c.published_projects == ()
        assert summary_c.failed_projects == (ProjectId("proj-b"),)
        assert summary_c.skipped_blocked_projects == (ProjectId("proj-p1"),)
        assert summary_c.timed_out is True
        assert final_c.slot_states[0].state == SlotState.FOREIGN_OCCUPIED.value
        assert final_c.slot_states[1].state == SlotState.FREE.value
        assert (runtime_c / "isolation" / "worker-slot-0.lock").stat().st_ino == slot0_ino_before
        assert not table_c.is_slot_occupied(1)
        assert final_c.epoch_active is False
        assert port_c.final_fence_confirmed is True
        on_disk_c = EpochFenceStore(runtime_c).read()
        assert on_disk_c is not None and on_disk_c.mode == "stop_epoch" and on_disk_c.active is False
    finally:
        if slot_fd_c >= 0:
            os.close(slot_fd_c)
        monkeypatch.setattr(os, "fsync", orig_fsync)
        monkeypatch.delenv("QEXP_DELAY_ISOLATION_FSYNC", raising=False)
        monkeypatch.delenv("QEXP_DELAY_ISOLATION_FLAG", raising=False)
        release_c.write_text("go", encoding="utf-8")
        if proc_c.poll() is None:
            proc_c.kill()
        proc_c.wait(timeout=5.0)
        port_c.close()


_INVOKED_WORKER_STUB_BODY = """
    import socket, sys
    from pathlib import Path
    from qqtools.plugins.qexp.isolation.contracts import (
        OperationKind,
        PublishMachineSnapshotResponsePayload,
    )
    from qqtools.plugins.qexp.isolation.worker import (
        HandlerRegistry,
        HandlerResult,
        WorkerRuntime,
    )
    from qqtools.plugins.qexp.kernel import EffectStatus

    runtime_root = Path(sys.argv[2])
    channel_fd = int(sys.argv[3])
    slot_fd = int(sys.argv[4])
    slot_index = int(sys.argv[5])
    marker_dir = Path(sys.argv[6])

    def noop(env, actor, fence, budget):
        return HandlerResult(effect_status=EffectStatus.PROVEN_NO_EFFECT)

    def handle_snapshot(env, actor, fence, budget):
        marker_dir.mkdir(parents=True, exist_ok=True)
        (marker_dir / f"{env.binding_key.project_id.value}.invoked").write_text("1", encoding="utf-8")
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
        reg.register(kind, handle_snapshot if kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT else noop)
    runtime = WorkerRuntime(runtime_root, reg.freeze())
    sock = socket.socket(fileno=channel_fd)
    raise SystemExit(runtime.serve_pool(sock, slot_fd=slot_fd, slot_index=slot_index))
"""


@pytest.mark.parametrize(
    ("initial_bytes", "cutoff_kind", "expect_commit", "expect_timed_out"),
    [
        (1, "request", False, False),
        (0, "request", False, False),
        (1, "stop_epoch", False, True),
        (0, "stop_epoch", False, True),
        (1, "stop_epoch_end_poll", False, True),
        (1, "request_before_deadline", True, False),
    ],
)
def test_i2a_interrupted_sending_frame_enforces_request_and_stop_cutoffs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_bytes: int,
    cutoff_kind: str,
    expect_commit: bool,
    expect_timed_out: bool,
) -> None:
    """Reproduce Astra R3 P1 I-2a: interrupted SENDING frames obey request and stop_epoch cutoffs."""
    import dataclasses

    script = _write_script(tmp_path, "worker_i2a_send.py", _INVOKED_WORKER_STUB_BODY)
    marker_dir = tmp_path / f"markers-{cutoff_kind}-{initial_bytes}"
    runtime_root = tmp_path / f"rt-{cutoff_kind}-{initial_bytes}"
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir)),
        worker_env=_child_env(),
    )
    orig_send = socket.socket.send
    try:
        port.begin_epoch()
        port.drain_normal_epoch(grace_seconds=0.5)
        port.begin_stop_epoch(budget_seconds=2.0)
        base_req = _make_stop_snapshot_request("proj-b", request_id="req-send-b", tx_id="tx-send-b")

        if cutoff_kind in ("request", "request_before_deadline"):
            cutoff = time.monotonic() + 0.75
            req = dataclasses.replace(base_req, deadline_mono=cutoff)
        else:
            cutoff = port._stop_epoch_deadline_mono
            assert cutoff is not None
            req = base_req

        attempts: list[int] = []

        def _short_send(sock: socket.socket, data: bytes, *args: Any) -> int:
            if attempts:
                raise BlockingIOError()
            if initial_bytes == 0:
                attempts.append(0)
                raise BlockingIOError()
            sent = orig_send(sock, data[:initial_bytes], *args)
            attempts.append(sent)
            return sent

        monkeypatch.setattr(socket.socket, "send", _short_send)
        receipt = port.submit(req)
        assert attempts == [initial_bytes]
        assert port._slots[receipt.worker_slot].state is SlotState.SENDING

        late_sends: list[int] = []

        def _record_send(sock: socket.socket, data: bytes, *args: Any) -> int:
            late_sends.append(len(data))
            return orig_send(sock, data, *args)

        monkeypatch.setattr(socket.socket, "send", _record_send)

        if expect_commit:
            assert time.monotonic() < cutoff
            ev = _poll_until_events(port, 1)[0]
            summary = port.end_stop_epoch()
            assert late_sends
            assert ev.authority_status is AuthorityStatus.CURRENT
            assert ev.effect_status is EffectStatus.COMMITTED
            assert (marker_dir / "proj-b.invoked").exists()
            assert summary.published_projects == (ProjectId("proj-b"),)
            assert summary.failed_projects == ()
            assert summary.timed_out is False
            return

        sleep_s = max(0.0, cutoff - time.monotonic() + 0.05)
        time.sleep(sleep_s)
        assert time.monotonic() >= cutoff + 0.04

        if cutoff_kind == "stop_epoch_end_poll":
            summary = port.end_stop_epoch()
            ev_batch = port.poll(max_events=8)
            assert len(ev_batch) == 1
            ev = ev_batch[0]
        else:
            ev = _poll_until_events(port, 1)[0]
            summary = port.end_stop_epoch()

        assert late_sends == []
        assert ev.authority_status is AuthorityStatus.STALE_FENCED
        assert ev.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert ev.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        assert not (marker_dir / "proj-b.invoked").exists()
        assert summary.published_projects == ()
        assert summary.failed_projects == (ProjectId("proj-b"),)
        assert summary.timed_out is expect_timed_out
        assert port._slots[receipt.worker_slot].state is SlotState.FREE
    finally:
        monkeypatch.setattr(socket.socket, "send", orig_send)
        port.close()


@pytest.mark.parametrize(
    ("initial_bytes", "cutoff_kind", "expect_commit", "expect_timed_out"),
    [
        (1, "request", False, False),
        (0, "request", False, False),
        (1, "stop_epoch", False, True),
        (0, "stop_epoch", False, True),
        (1, "request_before_deadline", True, False),
    ],
)
def test_i2a_two_slot_poll_straddling_cutoff_fences_second_slot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_bytes: int,
    cutoff_kind: str,
    expect_commit: bool,
    expect_timed_out: bool,
) -> None:
    """Two-slot poll straddling B's cutoff while A's idle write runs never sends late bytes to B."""
    import dataclasses
    import selectors

    script = _write_script(tmp_path, "worker_i2a_two_slot.py", _INVOKED_WORKER_STUB_BODY)
    marker_dir = tmp_path / f"markers-two-{cutoff_kind}-{initial_bytes}"
    runtime_root = tmp_path / f"rt-two-{cutoff_kind}-{initial_bytes}"
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir)),
        worker_env=_child_env(),
    )
    orig_send = socket.socket.send
    orig_write_assign = port._slot_table.write_slot_assignment_bounded
    try:
        port.begin_epoch()
        port.drain_normal_epoch(grace_seconds=0.1)
        stop_budget = 1.6 if cutoff_kind == "stop_epoch" else 2.0
        port.begin_stop_epoch(budget_seconds=stop_budget)

        # Submit A on slot 0 and wait for its response socket to become readable without polling the pool.
        req_a = _make_stop_snapshot_request("proj-a", request_id="req-two-a", tx_id="tx-two-a")
        receipt_a = port.submit(req_a)
        assert receipt_a.worker_slot == 0
        sock_a = port._slots[0]._sock
        assert sock_a is not None
        with selectors.DefaultSelector() as sel:
            sel.register(sock_a, selectors.EVENT_READ)
            ready = sel.select(timeout=5.0)
        assert ready, "Slot 0 response socket did not become readable in time"

        base_req_b = _make_stop_snapshot_request("proj-b", request_id="req-two-b", tx_id="tx-two-b")
        if cutoff_kind in ("request", "request_before_deadline"):
            b_cutoff = time.monotonic() + (0.85 if expect_commit else 0.65)
            req_b = dataclasses.replace(base_req_b, deadline_mono=b_cutoff)
        else:
            b_cutoff = port._stop_epoch_deadline_mono
            assert b_cutoff is not None
            req_b = base_req_b

        attempts: list[int] = []

        def _short_send(sock: socket.socket, data: bytes, *args: Any) -> int:
            if attempts:
                raise BlockingIOError()
            if initial_bytes == 0:
                attempts.append(0)
                raise BlockingIOError()
            sent = orig_send(sock, data[:initial_bytes], *args)
            attempts.append(sent)
            return sent

        monkeypatch.setattr(socket.socket, "send", _short_send)
        receipt_b = port.submit(req_b)
        assert receipt_b.worker_slot == 1
        assert attempts == [initial_bytes]
        slot_b = port._slots[1]
        assert slot_b.state is SlotState.SENDING
        b_sock = slot_b._sock
        assert b_sock is not None

        b_sends: list[tuple[float, int]] = []

        def _record_b_send(sock: socket.socket, data: bytes, *args: Any) -> int:
            if sock is b_sock:
                b_sends.append((time.monotonic(), len(data)))
            return orig_send(sock, data, *args)

        hold_state: dict[str, Any] = {"entered": False, "released_at": 0.0}

        def _hold_slot0_idle(record: Any, *, deadline_mono: float) -> bool:
            if not hold_state["entered"] and record.slot_index == 0 and record.phase == "idle":
                hold_state["entered"] = True
                if expect_commit:
                    time.sleep(0.02)
                else:
                    while time.monotonic() < b_cutoff + 0.02:
                        time.sleep(min(0.01, max(0.001, (b_cutoff + 0.02) - time.monotonic())))
                hold_state["released_at"] = time.monotonic()
            return orig_write_assign(record, deadline_mono=deadline_mono)

        monkeypatch.setattr(socket.socket, "send", _record_b_send)
        monkeypatch.setattr(port._slot_table, "write_slot_assignment_bounded", _hold_slot0_idle)

        # Single ordinary poll() starts BEFORE B's cutoff and crosses it during A's idle assignment write.
        assert time.monotonic() < b_cutoff
        events = port.poll(max_events=8)
        assert hold_state["entered"] is True

        events_by_proj = {ev.binding_key.project_id.value: ev for ev in events}
        assert "proj-a" in events_by_proj
        ev_a = events_by_proj["proj-a"]
        assert ev_a.authority_status is AuthorityStatus.CURRENT
        assert ev_a.effect_status is EffectStatus.COMMITTED
        assert (marker_dir / "proj-a.invoked").exists()

        if expect_commit:
            assert hold_state["released_at"] < b_cutoff
            assert b_sends and all(ts < b_cutoff for ts, _ in b_sends)
            if "proj-b" in events_by_proj:
                ev_b = events_by_proj["proj-b"]
            else:
                ev_b = _poll_until_events(port, 1)[0]
            summary = port.end_stop_epoch()
            assert ev_b.authority_status is AuthorityStatus.CURRENT
            assert ev_b.effect_status is EffectStatus.COMMITTED
            assert (marker_dir / "proj-b.invoked").exists()
            assert summary.published_projects == (ProjectId("proj-a"), ProjectId("proj-b"))
            assert summary.failed_projects == ()
            assert summary.timed_out is False
            return

        assert hold_state["released_at"] >= b_cutoff + 0.02
        assert "proj-b" in events_by_proj
        ev_b = events_by_proj["proj-b"]
        assert b_sends == []
        assert ev_b.authority_status is AuthorityStatus.STALE_FENCED
        assert ev_b.effect_status is EffectStatus.PROVEN_NO_EFFECT
        assert ev_b.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
        assert not (marker_dir / "proj-b.invoked").exists()
        assert b_sock.fileno() == -1
        assert slot_b._sock is not b_sock
        _wait_for(lambda: (port.poll(max_events=0), slot_b.state is SlotState.FREE)[1], timeout_s=2.0)

        summary = port.end_stop_epoch()
        assert summary.published_projects == (ProjectId("proj-a"),)
        assert summary.failed_projects == (ProjectId("proj-b"),)
        assert summary.timed_out is expect_timed_out
        assert not (marker_dir / "proj-b.invoked").exists()
    finally:
        monkeypatch.setattr(socket.socket, "send", orig_send)
        monkeypatch.setattr(port._slot_table, "write_slot_assignment_bounded", orig_write_assign)
        port.close()


@pytest.mark.parametrize("phase", ["initial_flush", "poll_resume"])
def test_i2a_multi_send_short_write_stops_at_deadline_mid_flush(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Single FrameWriter.flush stops before its next sock.send() once deadline expires mid-flush."""
    import dataclasses

    script = _write_script(tmp_path, "worker_i2a_midflush.py", _INVOKED_WORKER_STUB_BODY)
    marker_dir = tmp_path / f"markers-midflush-{phase}"
    runtime_root = tmp_path / f"rt-midflush-{phase}"
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir)),
        worker_env=_child_env(),
    )
    orig_send = socket.socket.send
    try:
        port.begin_epoch()
        port.drain_normal_epoch(grace_seconds=0.5)
        port.begin_stop_epoch(budget_seconds=2.0)

        cutoff = time.monotonic() + 0.85
        base_req = _make_stop_snapshot_request("proj-b", request_id="req-midflush", tx_id="tx-midflush")
        req = dataclasses.replace(base_req, deadline_mono=cutoff)

        send_calls: list[int] = []
        if phase == "initial_flush":

            def _cross_on_first_send(sock: socket.socket, data: bytes, *args: Any) -> int:
                send_calls.append(len(data))
                if len(send_calls) == 1:
                    sent = orig_send(sock, data[:1], *args)
                    while time.monotonic() < cutoff + 0.01:
                        time.sleep(min(0.01, max(0.001, (cutoff + 0.01) - time.monotonic())))
                    return sent
                raise AssertionError("Unexpected sock.send() after deadline expired mid-flush")

            monkeypatch.setattr(socket.socket, "send", _cross_on_first_send)
            with pytest.raises(ContractViolationError) as exc_info:
                port.submit(req)
            assert exc_info.value.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
            assert len(send_calls) == 1
            assert port._slots[0]._sock is None
            _wait_for(lambda: (port.poll(max_events=0), port._slots[0].state is SlotState.FREE)[1], timeout_s=2.0)
        else:
            initial_attempts: list[int] = []

            def _initial_eagain(sock: socket.socket, data: bytes, *args: Any) -> int:
                initial_attempts.append(len(data))
                raise BlockingIOError()

            monkeypatch.setattr(socket.socket, "send", _initial_eagain)
            receipt = port.submit(req)
            assert initial_attempts
            slot_b = port._slots[receipt.worker_slot]
            b_sock = slot_b._sock
            assert b_sock is not None
            assert slot_b.state is SlotState.SENDING

            def _cross_on_resume_send(sock: socket.socket, data: bytes, *args: Any) -> int:
                send_calls.append(len(data))
                if len(send_calls) == 1:
                    sent = orig_send(sock, data[:1], *args)
                    while time.monotonic() < cutoff + 0.01:
                        time.sleep(min(0.01, max(0.001, (cutoff + 0.01) - time.monotonic())))
                    return sent
                raise AssertionError("Unexpected sock.send() after deadline expired mid-flush")

            monkeypatch.setattr(socket.socket, "send", _cross_on_resume_send)
            events = port.poll(max_events=8)
            assert len(events) == 1
            ev = events[0]
            assert len(send_calls) == 1
            assert ev.authority_status is AuthorityStatus.STALE_FENCED
            assert ev.effect_status is EffectStatus.PROVEN_NO_EFFECT
            assert ev.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
            assert b_sock.fileno() == -1
            assert slot_b._sock is not b_sock
            _wait_for(lambda: (port.poll(max_events=0), slot_b.state is SlotState.FREE)[1], timeout_s=2.0)

        summary = port.end_stop_epoch()
        assert not (marker_dir / "proj-b.invoked").exists()
        assert summary.published_projects == ()
        assert summary.failed_projects == (ProjectId("proj-b"),)
        assert summary.timed_out is False
    finally:
        monkeypatch.setattr(socket.socket, "send", orig_send)
        port.close()


@pytest.mark.parametrize(
    ("initial_bytes", "recover_before_expiry"),
    [
        (0, True),
        (1, True),
        (0, False),
        (1, False),
    ],
)
def test_i2a_sending_past_overdue_never_strands_slot_and_enforces_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_bytes: int,
    recover_before_expiry: bool,
) -> None:
    """Incomplete sends stay in SENDING past overdue_seconds so recovery or send-deadline retirement always progresses."""
    import dataclasses
    import selectors

    script = _write_script(tmp_path, "worker_i2a_overdue_send.py", _INVOKED_WORKER_STUB_BODY)
    marker_dir = tmp_path / f"markers-ovs-{initial_bytes}-{recover_before_expiry}"
    runtime_root = tmp_path / f"rt-ovs-{initial_bytes}-{recover_before_expiry}"
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir)),
        worker_env=_child_env(),
        overdue_seconds=0.10,
    )
    orig_send = socket.socket.send
    try:
        epoch_before = port.begin_epoch()
        cutoff = time.monotonic() + 0.70
        req_b = dataclasses.replace(
            _make_stop_snapshot_request("proj-b", request_id="req-ovs-b", tx_id="tx-ovs-b"),
            deadline_mono=cutoff,
        )

        block_sends = True
        attempts: list[int] = []

        def _controlled_send(sock: socket.socket, data: bytes, *args: Any) -> int:
            if block_sends:
                if attempts or initial_bytes == 0:
                    attempts.append(0)
                    raise BlockingIOError()
                sent = orig_send(sock, data[:initial_bytes], *args)
                attempts.append(sent)
                return sent
            return orig_send(sock, data, *args)

        monkeypatch.setattr(socket.socket, "send", _controlled_send)
        receipt_b = port.submit(req_b)
        slot_b = port._slots[receipt_b.worker_slot]
        b_sock = slot_b._sock
        assert b_sock is not None
        assert slot_b.state is SlotState.SENDING

        # Cross overdue_seconds (0.10s) while still strictly before send deadline.
        time.sleep(0.15)
        assert time.monotonic() < cutoff
        assert port.poll(max_events=8) == ()
        assert slot_b.state is SlotState.SENDING
        interest = slot_b.poll_interest()
        assert interest is not None and (interest[1] & selectors.EVENT_WRITE) != 0

        if recover_before_expiry:
            block_sends = False
            ev_b = _poll_until_events(port, 1)[0]
            assert ev_b.authority_status is AuthorityStatus.CURRENT
            assert ev_b.effect_status is EffectStatus.COMMITTED
            assert (marker_dir / "proj-b.invoked").exists()
        else:
            while time.monotonic() < cutoff + 0.03:
                time.sleep(0.01)
            block_sends = False
            ev_b = _poll_until_events(port, 1)[0]
            assert ev_b.authority_status is AuthorityStatus.STALE_FENCED
            assert ev_b.effect_status is EffectStatus.PROVEN_NO_EFFECT
            assert ev_b.reason == IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref()
            assert b_sock.fileno() == -1
            assert not (marker_dir / "proj-b.invoked").exists()
            _wait_for(lambda: (port.poll(max_events=0), slot_b.state is SlotState.FREE)[1], timeout_s=2.0)

        # Unrelated binding proceeds cleanly in the same epoch (no epoch reset needed).
        monkeypatch.setattr(socket.socket, "send", orig_send)
        req_c = _make_stop_snapshot_request("proj-c", request_id="req-ovs-c", tx_id="tx-ovs-c")
        port.submit(req_c)
        ev_c = _poll_until_events(port, 1)[0]
        assert ev_c.authority_status is AuthorityStatus.CURRENT
        assert ev_c.effect_status is EffectStatus.COMMITTED
        assert (marker_dir / "proj-c.invoked").exists()
        assert port.current_epoch == epoch_before
    finally:
        monkeypatch.setattr(socket.socket, "send", orig_send)
        port.close()


def test_normal_epoch_stalled_slot_assignment_respects_request_deadline_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-3: Stalled assignment fsync in normal epoch fails closed at request deadline without blocking reactor."""
    import dataclasses

    marker_dir = tmp_path / "markers-normal-assign"
    marker_dir.mkdir()
    delay_site = tmp_path / "delay_normal_assign_site"
    delay_site.mkdir()
    (delay_site / "sitecustomize.py").write_text(
        textwrap.dedent(
            """
            import os, time
            if os.environ.get("QEXP_DELAY_ASSIGN_FSYNC") == "1":
                _orig_fsync = os.fsync
                def _slow_fsync(fd):
                    try:
                        target = os.readlink(f"/proc/self/fd/{fd}")
                    except OSError:
                        target = ""
                    if "assign.json" in target or ".worker-slot-" in target:
                        time.sleep(3.1)
                    return _orig_fsync(fd)
                os.fsync = _slow_fsync
            """
        ),
        encoding="utf-8",
    )
    script = _write_script(tmp_path, "normal_assign_stall_worker.py", _INVOKED_WORKER_STUB_BODY)
    runtime_root = tmp_path / "rt-normal-assign-stall"
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir)),
        worker_env=_child_env(),
    )
    try:
        port.begin_epoch()
        # Warm up slot 0 with a normal request first (proves persistent helper fast path works cleanly).
        req_warm = dataclasses.replace(
            _make_stop_snapshot_request("proj-warm", request_id="req-na-warm", tx_id="tx-na-warm"),
            deadline_mono=time.monotonic() + 5.0,
        )
        port.submit(req_warm)
        ev_warm = _poll_until_events(port, 1)[0]
        assert ev_warm.effect_status is EffectStatus.COMMITTED
        assert (marker_dir / "proj-warm.invoked").exists()

        # Inject stalled assignment fsync during NORMAL epoch with a tight 0.35s deadline.
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        monkeypatch.setenv("QEXP_DELAY_ASSIGN_FSYNC", "1")
        t_start = time.monotonic()
        req_stalled = dataclasses.replace(
            _make_stop_snapshot_request("proj-stalled", request_id="req-na-stalled", tx_id="tx-na-stalled"),
            deadline_mono=t_start + 0.35,
        )
        with pytest.raises(ContractViolationError):
            port.submit(req_stalled)
        elapsed = time.monotonic() - t_start
        # Bounded well below the 3.1s injected stall, and frame was NEVER flushed to worker.
        assert elapsed < 1.5, f"Normal-epoch stalled assignment blocked for {elapsed:.2f}s"
        assert not (marker_dir / "proj-stalled.invoked").exists()

        # Clear stall -> subsequent normal-epoch request succeeds cleanly via freshly respawned helper.
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_FSYNC", raising=False)
        req_ok = dataclasses.replace(
            _make_stop_snapshot_request("proj-ok", request_id="req-na-ok", tx_id="tx-na-ok"),
            deadline_mono=time.monotonic() + 5.0,
        )
        port.submit(req_ok)
        ev_ok = _poll_until_events(port, 1)[0]
        assert ev_ok.effect_status is EffectStatus.COMMITTED
        assert (marker_dir / "proj-ok.invoked").exists()
    finally:
        monkeypatch.delenv("QEXP_DELAY_ASSIGN_FSYNC", raising=False)
        port.close()


def test_normal_epoch_stalled_idle_assignment_write_bounded_and_delivers_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-3: Normal-epoch stall on post-reply idle assign.json write stays bounded and still delivers PortEvent."""
    import dataclasses
    import selectors

    marker_dir = tmp_path / "markers-normal-idle-assign"
    marker_dir.mkdir()
    delay_site = tmp_path / "delay_idle_assign_site"
    delay_site.mkdir()
    (delay_site / "sitecustomize.py").write_text(
        textwrap.dedent(
            """
            import os, time
            if os.environ.get("QEXP_DELAY_IDLE_ASSIGN_FSYNC") == "1":
                _orig_fsync = os.fsync
                def _slow_idle_fsync(fd):
                    try:
                        target = os.readlink(f"/proc/self/fd/{fd}")
                    except OSError:
                        target = ""
                    if "assign.json" in target or ".worker-slot-" in target:
                        time.sleep(3.1)
                    return _orig_fsync(fd)
                os.fsync = _slow_idle_fsync
            """
        ),
        encoding="utf-8",
    )
    script = _write_script(tmp_path, "normal_idle_assign_stall_worker.py", _INVOKED_WORKER_STUB_BODY)
    runtime_root = tmp_path / "rt-normal-idle-assign-stall"
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir)),
        worker_env=_child_env(),
    )
    try:
        port.begin_epoch()
        # Submit normal-epoch request WITHOUT stalling assign write; wait until response socket is readable.
        req_a = dataclasses.replace(
            _make_stop_snapshot_request("proj-idle-a", request_id="req-ni-a", tx_id="tx-ni-a"),
            deadline_mono=time.monotonic() + 5.0,
        )
        receipt = port.submit(req_a)
        sock = port._slots[receipt.worker_slot]._sock
        assert sock is not None
        with selectors.DefaultSelector() as sel:
            sel.register(sock, selectors.EVENT_READ)
            assert sel.select(timeout=5.0), "Worker reply did not arrive"

        # Enable 3.1s fsync stall ONLY for the post-reply idle assignment write during normal poll()!
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        monkeypatch.setenv("QEXP_DELAY_IDLE_ASSIGN_FSYNC", "1")
        t_poll = time.monotonic()
        events = port.poll(max_events=8)
        elapsed = time.monotonic() - t_poll
        assert len(events) == 1
        assert events[0].effect_status is EffectStatus.COMMITTED
        assert (marker_dir / "proj-idle-a.invoked").exists()
        # Bounded around _NORMAL_IDLE_ASSIGN_TIMEOUT_SECONDS (0.5s), well below the 3.1s stall!
        assert elapsed < 1.5, f"Normal-epoch idle assignment stall blocked poll() for {elapsed:.2f}s"

        # Clear stall -> subsequent normal-epoch request succeeds cleanly.
        monkeypatch.delenv("QEXP_DELAY_IDLE_ASSIGN_FSYNC", raising=False)
        req_b = dataclasses.replace(
            _make_stop_snapshot_request("proj-idle-b", request_id="req-ni-b", tx_id="tx-ni-b"),
            deadline_mono=time.monotonic() + 5.0,
        )
        port.submit(req_b)
        ev_b = _poll_until_events(port, 1)[0]
        assert ev_b.effect_status is EffectStatus.COMMITTED
        assert (marker_dir / "proj-idle-b.invoked").exists()
    finally:
        monkeypatch.delenv("QEXP_DELAY_IDLE_ASSIGN_FSYNC", raising=False)
        port.close()


def test_normal_epoch_four_simultaneous_stalled_idle_writes_share_single_poll_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simultaneous post-reply idle-write stalls across all 4 slots share ONE poll timeout window."""
    import dataclasses
    import selectors

    marker_dir = tmp_path / "markers-four-idle-assign"
    marker_dir.mkdir()
    delay_site = tmp_path / "delay_four_idle_assign_site"
    delay_site.mkdir()
    (delay_site / "sitecustomize.py").write_text(
        textwrap.dedent(
            """
            import os, time
            if os.environ.get("QEXP_DELAY_IDLE_ASSIGN_FSYNC") == "1":
                _orig_fsync = os.fsync
                def _slow_idle_fsync(fd):
                    try:
                        target = os.readlink(f"/proc/self/fd/{fd}")
                    except OSError:
                        target = ""
                    if "assign.json" in target or ".worker-slot-" in target:
                        time.sleep(3.1)
                    return _orig_fsync(fd)
                os.fsync = _slow_idle_fsync
            """
        ),
        encoding="utf-8",
    )
    script = _write_script(tmp_path, "four_idle_assign_stall_worker.py", _INVOKED_WORKER_STUB_BODY)
    runtime_root = tmp_path / "rt-four-idle-assign-stall"
    port = PooledWorkerPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        owner_instance_id=_INSTANCE_ID,
        worker_command_builder=_pool_script_builder(script, str(marker_dir)),
        worker_env=_child_env(),
    )
    try:
        port.begin_epoch()
        receipts = []
        for idx in range(WORKER_SLOT_CAPACITY):
            req = dataclasses.replace(
                _make_stop_snapshot_request(
                    f"proj-four-{idx}",
                    request_id=f"req-four-{idx}",
                    tx_id=f"tx-four-{idx}",
                ),
                deadline_mono=time.monotonic() + 5.0,
            )
            receipts.append(port.submit(req))
        assert len({r.worker_slot for r in receipts}) == WORKER_SLOT_CAPACITY

        # Wait until ALL 4 worker response sockets are readable before enabling the idle-write stall.
        deadline = time.monotonic() + 5.0
        remaining_slots = {r.worker_slot for r in receipts}
        while remaining_slots and time.monotonic() < deadline:
            with selectors.DefaultSelector() as sel:
                for slot_idx in list(remaining_slots):
                    sock = port._slots[slot_idx]._sock
                    assert sock is not None
                    sel.register(sock, selectors.EVENT_READ, data=slot_idx)
                for key, _ in sel.select(timeout=max(0.05, deadline - time.monotonic())):
                    remaining_slots.discard(key.data)
        assert not remaining_slots, f"Worker replies did not arrive on slots {remaining_slots}"

        # Enable 3.1s fsync stall ONLY for post-reply idle assignment writes across all 4 slots!
        monkeypatch.setenv("PYTHONPATH", f"{delay_site}{os.pathsep}{SRC_ROOT}")
        monkeypatch.setenv("QEXP_DELAY_IDLE_ASSIGN_FSYNC", "1")
        t_poll = time.monotonic()
        events = port.poll(max_events=8)
        elapsed = time.monotonic() - t_poll
        assert len(events) == WORKER_SLOT_CAPACITY
        assert all(ev.effect_status is EffectStatus.COMMITTED for ev in events)
        for idx in range(WORKER_SLOT_CAPACITY):
            assert (marker_dir / f"proj-four-{idx}.invoked").exists()
        # Shared single 0.5s window across all 4 slots: well below 2x (1.0s) and far below 4x (2.2s)!
        assert elapsed < 1.2, f"4 simultaneous idle-write stalls blocked single poll() for {elapsed:.2f}s"

        # Clear stall -> allow retired slots to reap to FREE, then subsequent normal-epoch request succeeds cleanly.
        monkeypatch.delenv("QEXP_DELAY_IDLE_ASSIGN_FSYNC", raising=False)
        reap_deadline = time.monotonic() + 5.0
        while time.monotonic() < reap_deadline and not any(slot.state is SlotState.FREE for slot in port._slots):
            port.poll(max_events=8)
            time.sleep(0.01)
        req_after = dataclasses.replace(
            _make_stop_snapshot_request("proj-four-after", request_id="req-four-after", tx_id="tx-four-after"),
            deadline_mono=time.monotonic() + 5.0,
        )
        port.submit(req_after)
        ev_after = _poll_until_events(port, 1)[0]
        assert ev_after.effect_status is EffectStatus.COMMITTED
        assert (marker_dir / "proj-four-after.invoked").exists()
    finally:
        monkeypatch.delenv("QEXP_DELAY_IDLE_ASSIGN_FSYNC", raising=False)
        port.close()


def test_slot_table_retired_helpers_respect_shared_close_deadline_and_cap_replacement(tmp_path: Path) -> None:
    """Blocked retired helpers cap replacement spawning and share ONE absolute close deadline."""
    from qqtools.plugins.qexp.isolation.sandbox import SlotAssignmentRecord
    from qqtools.plugins.qexp.kernel import BootId, HostId

    table = SlotLockTable(tmp_path / "rt-retired-helper-cap")
    timeouts: list[float] = []

    class _BlockedHelper:
        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            assert timeout is not None
            timeouts.append(timeout)
            time.sleep(min(timeout, 0.01))
            raise subprocess.TimeoutExpired("blocked-helper", timeout)

    table._retired_assign_helpers = [_BlockedHelper() for _ in range(12)]  # type: ignore[assignment]
    # Replacement is capped while any retired helper remains blocked (no new helper spawned).
    rec = SlotAssignmentRecord(
        protocol_version=PROTOCOL_VERSION,
        phase="idle",
        slot_index=0,
        executor_epoch=Epoch(1),
        host_id=HostId("host-cap"),
        boot_id=BootId("00000000-0000-4000-8000-000000000001"),
        pid_ns=1,
        pid=12345,
        start_ticks=1,
        binding_key=None,
        request_id=None,
        tx_id=None,
    )
    assert table.write_slot_assignment_bounded(rec, deadline_mono=time.monotonic() + 1.0) is False
    assert table._assign_helper is None

    # Passing an already-expired pool shutdown deadline spends ZERO wait time across all 12 helpers.
    table.close(deadline_mono=time.monotonic() - 0.01)
    assert timeouts == []

    # Passing a bounded close deadline shares ONE single budget across all 12 helpers.
    t0 = time.monotonic()
    table.close(deadline_mono=t0 + 0.04)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.15, f"Shared close deadline exceeded: {elapsed:.3f}s"
    assert sum(timeouts) <= 0.15
    table._retired_assign_helpers.clear()

    # Retiring a blocked active helper DURING write_slot_assignment_bounded must NOT fall through to write-assign.
    from unittest.mock import patch

    from qqtools.plugins.qexp.isolation import sandbox as _sb

    class _BlockedActive:
        stdin = stdout = None

        def poll(self) -> None:
            return None

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired("blocked-active", timeout or 0.0)

    table._assign_helper = _BlockedActive()  # type: ignore[assignment]
    table._assign_helper_env = {"STALE": "1"}
    with patch.object(_sb.subprocess, "Popen") as mock_popen:
        assert table.write_slot_assignment_bounded(rec, deadline_mono=time.monotonic() + 1.0) is False
        assert mock_popen.call_count == 0
    assert len(table._retired_assign_helpers) == 1
    table._retired_assign_helpers.clear()

    # An un-reaped timed-out one-shot write-assign fallback helper is also tracked and caps subsequent writes.
    blocked_oneshot = _BlockedActive()
    with (
        patch.object(SlotLockTable, "slot_assignment_path", return_value=tmp_path / "tab\tpath.assign.json"),
        patch.object(_sb.subprocess, "Popen", return_value=blocked_oneshot) as mock_popen,
    ):
        assert table.write_slot_assignment_bounded(rec, deadline_mono=time.monotonic() + 0.05) is False
        assert mock_popen.call_count == 1
        assert len(table._retired_assign_helpers) == 1
        # Next call is capped immediately without spawning another helper.
        assert table.write_slot_assignment_bounded(rec, deadline_mono=time.monotonic() + 1.0) is False
        assert mock_popen.call_count == 1
    table._retired_assign_helpers.clear()
