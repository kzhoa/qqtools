"""Integration tests for W2-D (N07 shared registration fencing + B-15/D14 observed_at propagation)."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.app.progress.projector import MAX_SNAPSHOT_V3_BYTES, publish_v3_snapshot
from qqtools.plugins.qexp.app.progress.reader import progress_snapshot_path
from qqtools.plugins.qexp.entry.worker import (
    REGISTRY_FILENAME,
    REGISTRY_SCHEMA_VERSION,
    StorageBindingAuthorityGuard,
    build_worker_registry,
)
from qqtools.plugins.qexp.isolation.codec import PROTOCOL_VERSION, CodecSchemaError, SchemaCodec
from qqtools.plugins.qexp.isolation.contracts import (
    BindingKey,
    OperationKind,
    PublishProgressRequestPayload,
    RequestEnvelope,
)
from qqtools.plugins.qexp.isolation.sandbox import EpochFenceStore
from qqtools.plugins.qexp.isolation.worker import WorkerMutationFence
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    ConflictError,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Incarnation,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    ValidationError,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActiveClaim,
    TaskAggregate,
    TaskCellStore,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, StrictJsonCodec, assert_lock_stack_empty, canonical_json_digest

_T0 = "2026-12-24T10:00:00Z"
_T1 = "2026-12-24T10:00:05Z"
_T2 = "2026-12-24T10:00:10Z"
_CODEC = StrictJsonCodec(max_depth=16)
_MACHINE = MachineName("gpu-fencing-01")
_PROJECT_ID = ProjectId("proj-prog-fence")
_RUNTIME_ID = RuntimeId("a" * 64)
_OTHER_RUNTIME_ID = RuntimeId("b" * 64)
_REG_GEN = Incarnation("1" * 32)
_SUCCESSOR_GEN = Incarnation("2" * 32)
_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_REG_GEN,
)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _make_req(
    task_id: TaskId,
    attempt_id: AttemptId,
    token: FencingToken,
    *,
    seq: int,
    update_id: str | None = None,
    current: int = 1,
    total: int = 10,
    message: str = "step",
    observed_at: str | None = None,
    producer_context_id: str = "ctx-w2d",
) -> PublishProgressRequestPayload:
    body = {
        "protocol_version": 3,
        "update_id": update_id or f"upd-{seq}",
        "activity": {"stage": "train", "current": current, "total": total, "unit": "batch", "message": message},
        "overall": {"current": current, "total": total, "unit": "batch", "label": "Epoch 1"},
        "metrics": {"loss": 1.0 / (current + 1)},
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }
    raw_json = _CODEC.encode_canonical_bytes(body).decode("utf-8")
    return PublishProgressRequestPayload(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=token,
        producer_context_id=producer_context_id,
        progress_seq=seq,
        payload_json=raw_json,
        payload_digest=Digest(_CODEC.digest(body)),
        observed_at=observed_at,
    )


def _init_project_and_task(
    tmp_path: Path,
    *,
    seed: int = 1,
    register: bool = True,
    lease_ttl_seconds: float | None = None,
    reg_now_utc: datetime | None = None,
) -> tuple[Path, ProjectStore, TaskAggregate]:
    shared_root = tmp_path / ".qexp"
    durable = DurableStore(codec=_CODEC)
    store = ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_CLI_ACTOR, project_id=_PROJECT_ID)
    if register:
        store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE,
                runtime_id=_RUNTIME_ID,
                shared_root=shared_root,
                registration_generation=_REG_GEN,
                lease_ttl_seconds=lease_ttl_seconds,
                now_utc=reg_now_utc,
            ),
            actor=_CLI_ACTOR,
        )
    tid = _task_id(seed)
    aid = AttemptId(task_id=tid, attempt_number=1)
    token = FencingToken(1)
    claim = TaskActiveClaim(
        attempt_id=aid,
        attempt_number=1,
        fencing_token=token,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        registration_generation=_REG_GEN,
        acquisition_id=AcquisitionId("acq-1"),
        assigned_gpus=(0,),
        assigned_cpus=4,
        authority_mode=AuthorityMode.HOLDER_BOUND,
    )
    attempt = TaskCurrentAttempt(attempt_id=aid, attempt_number=1, phase="running")
    agg = TaskAggregate(
        task_id=tid,
        name="fence-job",
        created_at=_T0,
        updated_at=_T0,
        phase="running",
        phase_changed_at=_T0,
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=Digest(canonical_json_digest({"cmd": ["train"]})),
        ),
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
        scheduling=TaskSchedulingState(queue_rank=1),
        next_attempt_number=2,
        active_claim=claim,
        current_attempt=attempt,
    )
    cell_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    fences = ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    tx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    res = cell_store.publish_task_via_tx(
        tx,
        tid,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed-{tid.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_AGENT_ACTOR,
        updated_at=_T0,
    )
    assert res.outcome == "won" and res.task is not None
    return shared_root, store, res.task


def _write_registry(runtime_root: Path, shared_root: Path, *, reg_gen: Incarnation = _REG_GEN) -> None:
    runtime_root.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "revision": 1,
        "bindings": [
            {
                "project_id": _PROJECT_ID.value,
                "shared_root": str(shared_root),
                "machine_name": _MACHINE.value,
                "enabled": True,
                "binding_generation": reg_gen.value,
                "runtime_id": _RUNTIME_ID.value,
                "runtime_root": str(runtime_root),
                "recovery_operation_id": None,
                "recovery_previous_generation": None,
                "recovery_confirmed_at": None,
            }
        ],
        "active_recoveries": {},
    }
    (runtime_root / REGISTRY_FILENAME).write_text(json.dumps(doc), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. N07 lock order (10 -> 67 -> 75) + B-15/D14 observed_at propagation
# ---------------------------------------------------------------------------


def test_eligible_registration_publishes_under_10_67_75_and_propagates_observed_at(tmp_path: Path) -> None:
    _, store, task = _init_project_and_task(tmp_path, seed=1)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    snap_path = progress_snapshot_path(store.layout, tid, aid)
    durable = DurableStore(codec=_CODEC)

    # Record lock acquisition order during publish_v3_snapshot.
    acquired: list[tuple[int, str]] = []
    orig_acquire_specs = store.locks.acquire_specs
    orig_exclusive = store.locks.exclusive

    def _trace_specs(specs: Any, **kwargs: Any) -> Any:
        for spec in specs:
            acquired.append((spec.key.rank, spec.mode))
        return orig_acquire_specs(specs, **kwargs)

    def _trace_exclusive(key: Any, **kwargs: Any) -> Any:
        acquired.append((key.rank, "exclusive"))
        return orig_exclusive(key, **kwargs)

    store.locks.acquire_specs = _trace_specs  # type: ignore[method-assign]
    store.locks.exclusive = _trace_exclusive  # type: ignore[method-assign]
    try:
        req1 = _make_req(tid, aid, tok, seq=1, update_id="u1", current=1, message="m1", observed_at=_T0)
        res1 = publish_v3_snapshot(store, req1, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
        assert res1.superseded is False
        assert res1.accepted_progress_seq == 1
    finally:
        store.locks.acquire_specs = orig_acquire_specs  # type: ignore[method-assign]
        store.locks.exclusive = orig_exclusive  # type: ignore[method-assign]

    assert_lock_stack_empty()
    # Ignore the pre-read SCHEMA(10, SH) from read_project_identity(); assert the held sequence ends with 10->67->75.
    assert acquired[-3:] == [(10, "shared"), (67, "shared"), (75, "exclusive")]

    snap1 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    assert snap1["reported_at"] == _T0
    assert snap1["advanced_at"] == _T0

    # Same update_id reuses both reported_at and advanced_at.
    req_same_upd = _make_req(
        tid,
        aid,
        tok,
        seq=2,
        update_id="u1",
        current=1,
        message="m1",
        observed_at=_T1,
        producer_context_id="ctx-restart",
    )
    res_same = publish_v3_snapshot(store, req_same_upd, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert res_same.superseded is False
    snap2 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    assert snap2["reported_at"] == _T0
    assert snap2["advanced_at"] == _T0

    # New update_id with same advancement_key updates reported_at to observed_at but reuses advanced_at.
    req_meta = _make_req(tid, aid, tok, seq=3, update_id="u2", current=1, message="m2", observed_at=_T1)
    publish_v3_snapshot(store, req_meta, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    snap3 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    assert snap3["reported_at"] == _T1
    assert snap3["advanced_at"] == _T0

    # New advancement_key updates both reported_at and advanced_at to observed_at.
    req_adv = _make_req(tid, aid, tok, seq=4, update_id="u3", current=2, message="m3", observed_at=_T2)
    publish_v3_snapshot(store, req_adv, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    snap4 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    assert snap4["reported_at"] == _T2
    assert snap4["advanced_at"] == _T2


def test_expired_lease_timestamp_alone_still_eligible(tmp_path: Path) -> None:
    past = datetime.now(timezone.utc) - timedelta(hours=2)
    _, store, task = _init_project_and_task(
        tmp_path,
        seed=2,
        lease_ttl_seconds=1.0,
        reg_now_utc=past,
    )
    assert task.active_claim is not None and task.current_attempt is not None
    req = _make_req(
        task.task_id,
        task.current_attempt.attempt_id,
        task.active_claim.fencing_token,
        seq=1,
        observed_at=_T0,
    )
    res = publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert res.superseded is False
    assert res.accepted_progress_seq == 1
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 2. Fail-closed rejections: superseded / retired / runtime mismatch / missing
# ---------------------------------------------------------------------------


def test_superseded_registration_rejected_fail_closed(tmp_path: Path) -> None:
    _, store, task = _init_project_and_task(tmp_path, seed=3)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    durable = DurableStore(codec=_CODEC)
    reg_store = RegistrationStore(store.layout, storage=durable, locks=store.locks)
    reg_store.supersede_registration(
        _MACHINE,
        expected_generation=_REG_GEN,
        superseded_by_generation=_SUCCESSOR_GEN,
        actor=_CLI_ACTOR,
    )

    req = _make_req(tid, aid, tok, seq=1, observed_at=_T0)
    with pytest.raises(ConflictError) as exc_info:
        publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert exc_info.value.code == "registration_superseded"
    assert not progress_snapshot_path(store.layout, tid, aid).exists()
    assert_lock_stack_empty()


def test_retired_registration_rejected_fail_closed(tmp_path: Path) -> None:
    past = datetime.now(timezone.utc) - timedelta(hours=2)
    _, store, task = _init_project_and_task(
        tmp_path,
        seed=4,
        lease_ttl_seconds=1.0,
        reg_now_utc=past,
    )
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    durable = DurableStore(codec=_CODEC)
    reg_store = RegistrationStore(store.layout, storage=durable, locks=store.locks)
    # Force transition directly via internal cell API for test setup because task is active.
    cur = reg_store.read_machine_registration(_MACHINE, ensure_durable=True)
    assert cur is not None
    with reg_store._locked(_MACHINE, write=True, global_reg=True):
        reg_store._write_transition_locked(
            _MACHINE,
            cur,
            "retired",
            ts=_T0,
            actor=_CLI_ACTOR,
            retired_at=_T0,
            retirement_reason="test_retire",
        )

    req = _make_req(tid, aid, tok, seq=1, observed_at=_T0)
    with pytest.raises(ConflictError) as exc_info:
        publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert exc_info.value.code == "registration_retired"
    assert not progress_snapshot_path(store.layout, tid, aid).exists()
    assert_lock_stack_empty()


def test_runtime_mismatch_and_missing_registration_rejected(tmp_path: Path) -> None:
    # Missing registration
    _, store_missing, task_missing = _init_project_and_task(tmp_path / "missing", seed=5, register=False)
    assert task_missing.active_claim is not None and task_missing.current_attempt is not None
    req_missing = _make_req(
        task_missing.task_id,
        task_missing.current_attempt.attempt_id,
        task_missing.active_claim.fencing_token,
        seq=1,
        observed_at=_T0,
    )
    with pytest.raises(ConflictError) as exc_info:
        publish_v3_snapshot(store_missing, req_missing, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert exc_info.value.code == "registration_not_registered"
    assert not progress_snapshot_path(
        store_missing.layout, task_missing.task_id, task_missing.current_attempt.attempt_id
    ).exists()

    # Runtime mismatch on shared registration
    shared_root, store_rt, task_rt = _init_project_and_task(tmp_path / "rt", seed=6, register=False)
    store_rt.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_OTHER_RUNTIME_ID,
            shared_root=shared_root,
            registration_generation=_REG_GEN,
        ),
        actor=_CLI_ACTOR,
    )
    assert task_rt.active_claim is not None and task_rt.current_attempt is not None
    req_rt = _make_req(
        task_rt.task_id,
        task_rt.current_attempt.attempt_id,
        task_rt.active_claim.fencing_token,
        seq=1,
        observed_at=_T0,
    )
    with pytest.raises(ConflictError) as exc_info_rt:
        publish_v3_snapshot(store_rt, req_rt, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert exc_info_rt.value.code == "registration_runtime_mismatch"
    assert not progress_snapshot_path(store_rt.layout, task_rt.task_id, task_rt.current_attempt.attempt_id).exists()
    assert_lock_stack_empty()


def test_worker_handler_returns_non_published_on_superseded_registration(tmp_path: Path) -> None:
    shared_root, store, task = _init_project_and_task(tmp_path / "proj", seed=7)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    rt_root = tmp_path / "rt"
    _write_registry(rt_root, shared_root, reg_gen=_REG_GEN)

    durable = DurableStore(codec=_CODEC)
    reg_store = RegistrationStore(store.layout, storage=durable, locks=store.locks)
    reg_store.supersede_registration(
        _MACHINE,
        expected_generation=_REG_GEN,
        superseded_by_generation=_SUCCESSOR_GEN,
        actor=_CLI_ACTOR,
    )

    guard = StorageBindingAuthorityGuard(rt_root)
    reg = build_worker_registry(rt_root, authority_guard=guard)
    handler = reg.get(OperationKind.PUBLISH_PROGRESS)
    bk = BindingKey(_RUNTIME_ID, _PROJECT_ID, _REG_GEN)
    env = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        request_id=RequestId("req-w2d-1"),
        tx_id=TxId("tx-w2d-1"),
        operation_kind=OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        canonical_shared_root=str(shared_root),
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions={},
        deadline_remaining_ms=5000,
        payload=_make_req(tid, aid, tok, seq=1, observed_at=_T0),
    )
    actor = VerifiedActor.for_principal(
        PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=PrincipalKind.LIVE_AGENT,
        capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        registration_generation=_REG_GEN,
    )
    budget = WorkBudget(
        WorkBudgetPolicy(items_limit=10, operations_limit=100, bytes_limit=1_000_000, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    fence = WorkerMutationFence(EpochFenceStore(rt_root), env, authority_guard=guard, require_agent_epoch=False)
    result = handler(env, actor, fence, budget)

    assert result.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert result.payload is not None
    assert result.payload.superseded is True
    assert result.payload.accepted_progress_seq == 0
    assert not progress_snapshot_path(store.layout, tid, aid).exists()
    # Execution authority untouched.
    after = store.reader.read_task(tid)
    assert after is not None and after.phase == "running"
    assert after.active_claim is not None and after.active_claim.fencing_token == tok
    assert_lock_stack_empty()


def test_observed_at_precedence_and_fallback(tmp_path: Path) -> None:
    _, store, task = _init_project_and_task(tmp_path, seed=11)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    snap_path = progress_snapshot_path(store.layout, tid, aid)
    durable = DurableStore(codec=_CODEC)

    # When both req.observed_at and now_utc are supplied, req.observed_at MUST win.
    req1 = _make_req(tid, aid, tok, seq=1, update_id="u1", current=1, observed_at=_T0)
    publish_v3_snapshot(store, req1, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T2)
    snap1 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    assert snap1["reported_at"] == _T0
    assert snap1["advanced_at"] == _T0

    # When req.observed_at is None, now_utc is used as fallback.
    req2 = _make_req(tid, aid, tok, seq=2, update_id="u2", current=2, observed_at=None)
    publish_v3_snapshot(store, req2, actor=_AGENT_ACTOR, registration_generation=_REG_GEN, now_utc=_T1)
    snap2 = durable.read_json_limited(snap_path, max_bytes=MAX_SNAPSHOT_V3_BYTES, record_type="progress_v3.snapshot")
    assert snap2["reported_at"] == _T1
    assert snap2["advanced_at"] == _T1
    assert_lock_stack_empty()


def test_eligible_registration_publishes_while_machine_draining(tmp_path: Path) -> None:
    shared_root, store, task = _init_project_and_task(tmp_path / "proj", seed=12)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    rt_root = tmp_path / "rt"
    _write_registry(rt_root, shared_root, reg_gen=_REG_GEN)
    # Mark binding disabled (draining) while registration itself stays "eligible".
    reg_file = rt_root / REGISTRY_FILENAME
    doc = json.loads(reg_file.read_text(encoding="utf-8"))
    doc["bindings"][0]["enabled"] = False
    reg_file.write_text(json.dumps(doc), encoding="utf-8")

    guard = StorageBindingAuthorityGuard(rt_root)
    reg = build_worker_registry(rt_root, authority_guard=guard)
    handler = reg.get(OperationKind.PUBLISH_PROGRESS)
    bk = BindingKey(_RUNTIME_ID, _PROJECT_ID, _REG_GEN)
    env = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        request_id=RequestId("req-w2d-drain"),
        tx_id=TxId("tx-w2d-drain"),
        operation_kind=OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        canonical_shared_root=str(shared_root),
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=False,
        source_revisions={},
        deadline_remaining_ms=5000,
        payload=_make_req(tid, aid, tok, seq=1, observed_at=_T0),
    )
    actor = VerifiedActor.for_principal(
        PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=PrincipalKind.LIVE_AGENT,
        capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        registration_generation=_REG_GEN,
    )
    budget = WorkBudget(
        WorkBudgetPolicy(items_limit=10, operations_limit=100, bytes_limit=1_000_000, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    fence = WorkerMutationFence(EpochFenceStore(rt_root), env, authority_guard=guard, require_agent_epoch=False)
    result = handler(env, actor, fence, budget)

    assert result.effect_status is EffectStatus.COMMITTED
    assert result.payload is not None
    assert result.payload.superseded is False
    assert result.payload.accepted_progress_seq == 1
    assert progress_snapshot_path(store.layout, tid, aid).exists()
    assert_lock_stack_empty()


def test_worker_handler_handles_corrupt_registration_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.app.progress import projector as projector_mod
    from qqtools.plugins.qexp.kernel import FailClosedError

    shared_root, store, task = _init_project_and_task(tmp_path / "proj", seed=13)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    rt_root = tmp_path / "rt"
    _write_registry(rt_root, shared_root, reg_gen=_REG_GEN)

    def _corrupt(*_args: Any, **_kwargs: Any) -> Any:
        raise FailClosedError("corrupt_registration_record", "simulated corrupt registration record")

    monkeypatch.setattr(projector_mod, "publish_v3_snapshot", _corrupt)

    guard = StorageBindingAuthorityGuard(rt_root)
    reg = build_worker_registry(rt_root, authority_guard=guard)
    handler = reg.get(OperationKind.PUBLISH_PROGRESS)
    bk = BindingKey(_RUNTIME_ID, _PROJECT_ID, _REG_GEN)
    env = RequestEnvelope(
        protocol_version=PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        request_id=RequestId("req-w2d-corrupt"),
        tx_id=TxId("tx-w2d-corrupt"),
        operation_kind=OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        canonical_shared_root=str(shared_root),
        registry_revision=Revision(1),
        delegator_principal=PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions={},
        deadline_remaining_ms=5000,
        payload=_make_req(tid, aid, tok, seq=1, observed_at=_T0),
    )
    actor = VerifiedActor.for_principal(
        PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=PrincipalKind.LIVE_AGENT,
        capabilities=effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT),
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        registration_generation=_REG_GEN,
    )
    budget = WorkBudget(
        WorkBudgetPolicy(items_limit=10, operations_limit=100, bytes_limit=1_000_000, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    fence = WorkerMutationFence(EpochFenceStore(rt_root), env, authority_guard=guard, require_agent_epoch=False)
    result = handler(env, actor, fence, budget)

    assert result.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert result.payload is not None
    assert result.payload.superseded is True
    assert result.payload.accepted_progress_seq == 0
    assert not progress_snapshot_path(store.layout, tid, aid).exists()
    assert_lock_stack_empty()


def test_tombstone_race_rejected_without_corrupting_authority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, store, task = _init_project_and_task(tmp_path, seed=8)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    durable = DurableStore(codec=_CODEC)
    tomb = TaskTombstone(
        task_id=tid,
        cleanup_obligation_id=OperationId("clean-8"),
        cleaned_at=_T1,
        cleaned_by_machine=_MACHINE,
        final_task_rev=task.rev or Revision(1),
        required_machines=(_MACHINE,),
        last_attempt_number=1,
        fencing_epoch=1,
    )

    # Inject tombstone strictly AFTER task pre-read and BEFORE PROGRESS_PROJECTION(75) acquisition.
    orig_exclusive = store.locks.exclusive
    injected = False

    def _inject_before_75(key: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal injected
        if not injected and key.rank == 75:
            injected = True
            durable.ensure_directory(store.layout.tombstones_dir)
            durable.atomic_replace_json(store.layout.tombstone_file(tid), tomb.to_dict(), max_bytes=4096)
        return orig_exclusive(key, *args, **kwargs)

    monkeypatch.setattr(store.locks, "exclusive", _inject_before_75)
    req = _make_req(tid, aid, tok, seq=1, observed_at=_T1)
    with pytest.raises(ConflictError) as exc_info:
        publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert injected is True
    assert exc_info.value.code == "task_cleaned"
    assert not progress_snapshot_path(store.layout, tid, aid).exists()
    after = store.reader.read_task(tid)
    assert after is not None and after.phase == "running"
    assert after.active_claim is not None and after.active_claim.fencing_token == tok
    assert_lock_stack_empty()


def test_concurrent_supersede_and_publish_never_publishes_after_supersede(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store, task = _init_project_and_task(tmp_path, seed=9)
    assert task.active_claim is not None and task.current_attempt is not None
    tid, aid, tok = task.task_id, task.current_attempt.attempt_id, task.active_claim.fencing_token
    durable = DurableStore(codec=_CODEC)
    reg_store = RegistrationStore(store.layout, storage=durable, locks=store.locks)

    entered_write = threading.Event()
    release_write = threading.Event()
    supersede_attempting_lock = threading.Event()
    supersede_done = threading.Event()
    errors: list[BaseException] = []

    orig_acquire_specs = store.locks.acquire_specs

    def _trace_acquire_specs(specs: Any, *args: Any, **kwargs: Any) -> Any:
        if any(s.key.rank == 67 and s.mode == "exclusive" for s in specs):
            supersede_attempting_lock.set()
        return orig_acquire_specs(specs, *args, **kwargs)

    monkeypatch.setattr(store.locks, "acquire_specs", _trace_acquire_specs)

    orig_replace = DurableStore.atomic_replace_advisory

    def _paused_replace(self: DurableStore, path: Path, data: bytes, *args: Any, **kwargs: Any) -> Any:
        if path == progress_snapshot_path(store.layout, tid, aid):
            entered_write.set()
            assert release_write.wait(timeout=5.0), "timed out waiting to release publish write"
        return orig_replace(self, path, data, *args, **kwargs)

    monkeypatch.setattr(DurableStore, "atomic_replace_advisory", _paused_replace)

    def _publish() -> None:
        try:
            req = _make_req(tid, aid, tok, seq=1, observed_at=_T0)
            publish_v3_snapshot(store, req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def _supersede() -> None:
        try:
            reg_store.supersede_registration(
                _MACHINE,
                expected_generation=_REG_GEN,
                superseded_by_generation=_SUCCESSOR_GEN,
                actor=_CLI_ACTOR,
            )
            supersede_done.set()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t_pub = threading.Thread(target=_publish)
    t_pub.start()
    assert entered_write.wait(timeout=5.0), "publisher never reached atomic_replace_advisory"

    # While publication holds 10 -> 67 -> 75, prove supersede reaches MACHINE(67, EX) and blocks.
    t_sup = threading.Thread(target=_supersede)
    t_sup.start()
    assert supersede_attempting_lock.wait(timeout=5.0), "supersede never attempted MACHINE(67, EX)"
    assert not supersede_done.wait(timeout=0.15), "supersede completed while publisher held MACHINE(67, SH)!"

    release_write.set()
    t_pub.join(timeout=5.0)
    t_sup.join(timeout=5.0)
    assert not t_pub.is_alive(), "publisher thread hung"
    assert not t_sup.is_alive(), "supersede thread hung"
    assert not errors, f"unexpected thread errors: {errors!r}"
    assert supersede_done.is_set()

    # Any subsequent late request from the superseded generation MUST fail closed.
    late_req = _make_req(tid, aid, tok, seq=99, observed_at=_T2)
    with pytest.raises(ConflictError) as exc_info:
        publish_v3_snapshot(store, late_req, actor=_AGENT_ACTOR, registration_generation=_REG_GEN)
    assert exc_info.value.code == "registration_superseded"
    snap = durable.read_json_limited(
        progress_snapshot_path(store.layout, tid, aid),
        max_bytes=MAX_SNAPSHOT_V3_BYTES,
        record_type="progress_v3.snapshot",
    )
    assert snap["progress_seq"] == 1
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 3. QXP2 PublishProgressRequestPayload observed_at codec round-trip
# ---------------------------------------------------------------------------


def test_qxp2_publish_progress_observed_at_round_trip() -> None:
    tid = _task_id(10)
    aid = AttemptId(task_id=tid, attempt_number=1)
    tok = FencingToken(1)
    codec = SchemaCodec()

    # With observed_at present
    pl_with = _make_req(tid, aid, tok, seq=1, observed_at=_T0)
    encoded_with = codec.encode_bytes(PublishProgressRequestPayload, pl_with, max_bytes=16_384)
    raw_with = json.loads(encoded_with.decode("utf-8"))
    assert raw_with["observed_at"] == _T0
    assert codec.decode_bytes(PublishProgressRequestPayload, encoded_with, max_bytes=16_384) == pl_with

    # With observed_at=None (omitted on wire for backward compatibility)
    pl_none = _make_req(tid, aid, tok, seq=1, observed_at=None)
    encoded_none = codec.encode_bytes(PublishProgressRequestPayload, pl_none, max_bytes=16_384)
    raw_none = json.loads(encoded_none.decode("utf-8"))
    assert "observed_at" not in raw_none
    decoded_none = codec.decode_bytes(PublishProgressRequestPayload, encoded_none, max_bytes=16_384)
    assert decoded_none == pl_none
    assert decoded_none.observed_at is None

    # Legacy wire dict omitting observed_at decodes cleanly with observed_at=None
    legacy_bytes = json.dumps(raw_none, separators=(",", ":"), sort_keys=True).encode("utf-8")
    assert codec.decode_bytes(PublishProgressRequestPayload, legacy_bytes, max_bytes=16_384).observed_at is None

    # Unknown extra field remains strictly rejected
    bad_dict = {**raw_none, "unexpected_future_field": "nope"}
    bad_bytes = json.dumps(bad_dict, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with pytest.raises(CodecSchemaError):
        codec.decode_bytes(PublishProgressRequestPayload, bad_bytes, max_bytes=16_384)

    # Invalid non-UTC observed_at rejected
    with pytest.raises(ValidationError):
        _make_req(tid, aid, tok, seq=1, observed_at="not-a-utc-ts")
