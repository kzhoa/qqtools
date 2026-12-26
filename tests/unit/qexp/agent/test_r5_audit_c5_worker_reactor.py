"""Unit regression tests for Wave-5 Track R5-C5 (T2-P1-02, T2-P1-06)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import projections as _pj
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.agent.dispatch import DispatchCoordinator
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitLane
from qqtools.plugins.qexp.agent.reactor import AgentReactor
from qqtools.plugins.qexp.agent.state import (
    BindingRuntimeState,
    LocalCleanupKey,
    PendingLocalCleanup,
    PrimaryEmptinessProof,
    QuiescenceLane,
    ReactorState,
)
from qqtools.plugins.qexp.agent.working_set import WorkingSetManager
from qqtools.plugins.qexp.entry import worker as _worker
from qqtools.plugins.qexp.machine import (
    AgentLifecycleStore,
    CapacityLedger,
    MachineIdentity,
    MachinePaths,
    ProjectBinding,
)

_NOW = datetime(2026, 12, 24, 21, 0, 0, tzinfo=timezone.utc)
_DIGEST_A = _k.Digest("a" * 64)
_DIGEST_B = _k.Digest("b" * 64)
_RT_ID = _k.RuntimeId("1" * 64)
_INST_ID = _k.InstanceId("2" * 32)
_BINDING_GEN = _k.Incarnation("inc-1")
_SHARED_ROOT = "/tmp/qexp-c5"
_RUNTIME_ROOT = "/tmp/qexp-c5-rt"


def _budget(*, items: int = 16, ops: int = 16) -> _k.WorkBudget:
    return _k.WorkBudget(
        _k.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=16 * 1024 * 1024,
            soft_deadline_ms=10_000,
            initial_batch_size=min(4, items),
        ),
        clock_ns=time.monotonic_ns,
    )


def _binding_key(project_id: str = "proj-c5") -> _iso.BindingKey:
    return _iso.BindingKey(
        runtime_id=_RT_ID,
        project_id=_k.ProjectId(project_id),
        binding_gen=_BINDING_GEN,
    )


def _make_fake_ctx(_tmp_path: Path) -> Any:
    bk = _binding_key()
    store = SimpleNamespace(
        layout=SimpleNamespace(),
        reader=SimpleNamespace(),
        locks=SimpleNamespace(hierarchy=SimpleNamespace()),
    )
    return SimpleNamespace(
        binding_key=bk,
        machine_name=_k.MachineName("m1"),
        registration_generation=_BINDING_GEN,
        store=store,
        durable=_s.DurableStore(),
    )


def _make_scope_envelope(
    scope_kind: str,
    *,
    scope_keys: tuple[str, ...] = (),
    continuation_cursor: str | None = None,
) -> Any:
    return SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(
            scope_kind=scope_kind,  # type: ignore[arg-type]
            scope_keys=scope_keys,
            continuation_cursor=continuation_cursor,
        )
    )


def _fake_machine_view() -> Any:
    return SimpleNamespace(
        unreserved_cpu_capacity=4,
        unreserved_gpu_capacity=1,
        group_gpu_usage={},
    )


# ---------------------------------------------------------------------------
# T2-P1-02 (worker): continuation forwarding & INCOMPLETE responses
# ---------------------------------------------------------------------------


def test_t2_p1_02_worker_primary_demand_forwards_and_emits_continuation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[Any] = []
    next_cont = {"lane": "gpu", "after_key": "k-512"}

    class _FakeEngine:
        def probe_primary_demand(self, mv, free_cap, lane, continuation=None, **_kw):  # type: ignore[no-untyped-def]
            calls.append((lane, continuation))
            return SimpleNamespace(
                state=_k.PrimaryDemandState.UNRESOLVED,
                reason=_k.ReasonRef("ready", "budget_exhausted"),
                coverage_proof=None,
                witness=None,
                next_continuation=next_cont if continuation is None else None,
            )

    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: _fake_machine_view())
    monkeypatch.setattr(_worker, "_discover_gather_maintenance_task_id", lambda _ctx, _mv: None)
    monkeypatch.setattr(_worker, "_read_outbox_revision_bounded", lambda _ctx: 7)
    monkeypatch.setattr(_worker, "_make_queue_engine", lambda _ctx: _FakeEngine())

    ctx = _make_fake_ctx(tmp_path)
    res1 = _worker._handle_observe_scope(ctx, _make_scope_envelope("primary_demand", scope_keys=("gpu",)), _budget())
    assert res1.payload.verdict is _k.ProofVerdict.INCOMPLETE
    assert res1.payload.more is True
    assert res1.payload.has_demand is None
    assert res1.payload.quiescent is None
    assert res1.payload.continuation_cursor is not None
    assert json.loads(res1.payload.continuation_cursor) == next_cont
    assert calls[0] == ("gpu", None)

    res2 = _worker._handle_observe_scope(
        ctx,
        _make_scope_envelope(
            "primary_demand",
            scope_keys=("gpu",),
            continuation_cursor=res1.payload.continuation_cursor,
        ),
        _budget(),
    )
    assert calls[1] == ("gpu", next_cont)
    assert res2.payload.more is False
    assert res2.payload.continuation_cursor is None


def test_t2_p1_02_worker_quiescence_forwards_and_emits_continuation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[Any] = []
    next_cont = {"lane": "cpu", "after_key": "k-512"}

    class _FakeEngine:
        def probe_quiescence(self, mv, mode="normal", continuation=None, **_kw):  # type: ignore[no-untyped-def]
            calls.append((mode, continuation))
            if continuation is None:
                return SimpleNamespace(
                    reason=_k.ReasonRef("ready", "budget_exhausted"),
                    coverage=SimpleNamespace(state=_pj.CoverageState.UNVERIFIED),
                    coverage_proof=None,
                    has_primary_demand=False,
                    quiescent=False,
                    next_continuation=next_cont,
                )
            return SimpleNamespace(
                reason=None,
                coverage=SimpleNamespace(state=_pj.CoverageState.VERIFIED),
                coverage_proof=SimpleNamespace(proof_digest=_DIGEST_A),
                has_primary_demand=False,
                quiescent=True,
                next_continuation=None,
            )

    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: _fake_machine_view())
    monkeypatch.setattr(_worker, "_discover_gather_maintenance_task_id", lambda _ctx, _mv: None)
    monkeypatch.setattr(_worker, "_read_outbox_revision_bounded", lambda _ctx: 3)
    monkeypatch.setattr(_worker, "_make_queue_engine", lambda _ctx: _FakeEngine())

    ctx = _make_fake_ctx(tmp_path)
    res1 = _worker._handle_observe_scope(ctx, _make_scope_envelope("quiescence"), _budget())
    assert res1.payload.verdict is _k.ProofVerdict.INCOMPLETE
    assert res1.payload.more is True
    assert res1.payload.continuation_cursor is not None
    assert calls[0] == ("normal", None)

    res2 = _worker._handle_observe_scope(
        ctx,
        _make_scope_envelope("quiescence", continuation_cursor=res1.payload.continuation_cursor),
        _budget(),
    )
    assert calls[1] == ("normal", next_cont)
    assert res2.payload.verdict is _k.ProofVerdict.VERIFIED
    assert res2.payload.more is False
    assert res2.payload.continuation_cursor is None
    assert res2.payload.quiescent is True


def test_t2_p1_02_worker_scope_fence_forwards_and_emits_continuation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[Any] = []
    next_cont = {"lane": "gpu", "after_key": "k-fence"}

    class _FakeVerifier:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def capture_vector(self, *_a: Any, **_kw: Any) -> tuple[str, Any, Any]:
            return ("ok", SimpleNamespace(all_entries=lambda: ()), ())

        def finalize_proof(self, _vec: Any) -> Any:
            return SimpleNamespace(
                verdict=_k.ProofVerdict.VERIFIED,
                proof=SimpleNamespace(proof_digest=_DIGEST_A),
                envelope=SimpleNamespace(reason=None),
            )

    class _FakeEngine:
        def probe_quiescence(self, mv, mode="normal", continuation=None, **_kw):  # type: ignore[no-untyped-def]
            calls.append((mode, continuation))
            if continuation is None:
                return SimpleNamespace(
                    coverage=SimpleNamespace(state=_pj.CoverageState.UNVERIFIED),
                    coverage_proof=None,
                    has_primary_demand=False,
                    quiescent=False,
                    next_continuation=next_cont,
                )
            return SimpleNamespace(
                coverage=SimpleNamespace(state=_pj.CoverageState.VERIFIED),
                coverage_proof=SimpleNamespace(proof_digest=_DIGEST_B),
                has_primary_demand=True,
                quiescent=False,
                next_continuation=None,
            )

    monkeypatch.setattr(_pj, "CoverageVerifier", _FakeVerifier)
    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: _fake_machine_view())
    monkeypatch.setattr(_worker, "_discover_gather_maintenance_task_id", lambda _ctx, _mv: None)
    monkeypatch.setattr(_worker, "_read_outbox_revision_bounded", lambda _ctx: 9)
    monkeypatch.setattr(_worker, "_make_queue_engine", lambda _ctx: _FakeEngine())

    ctx = _make_fake_ctx(tmp_path)
    res1 = _worker._handle_observe_scope(ctx, _make_scope_envelope("scope_fence"), _budget())
    assert res1.payload.verdict is _k.ProofVerdict.INCOMPLETE
    assert res1.payload.more is True
    assert res1.payload.continuation_cursor is not None
    assert calls[0] == ("normal", None)

    res2 = _worker._handle_observe_scope(
        ctx,
        _make_scope_envelope("scope_fence", continuation_cursor=res1.payload.continuation_cursor),
        _budget(),
    )
    assert calls[1] == ("normal", next_cont)
    assert res2.payload.verdict is _k.ProofVerdict.VERIFIED
    assert res2.payload.more is False
    assert res2.payload.continuation_cursor is None
    assert res2.payload.has_demand is True


@pytest.mark.parametrize("kind", ["primary_demand", "quiescence", "scope_fence"])
def test_t2_p1_02_worker_rejects_malformed_cursor(tmp_path: Path, kind: str) -> None:
    ctx = _make_fake_ctx(tmp_path)
    with pytest.raises(_k.ValidationError) as exc_info:
        _worker._handle_observe_scope(
            ctx,
            _make_scope_envelope(kind, continuation_cursor="{not-valid-json"),
            _budget(),
        )
    assert exc_info.value.code == "invalid_continuation_cursor"


# ---------------------------------------------------------------------------
# Reactor helpers for T2-P1-02 & T2-P1-06
# ---------------------------------------------------------------------------


class _FakePort:
    def __init__(self) -> None:
        self.submitted: list[Any] = []

    def submit(self, req: Any) -> _iso.SubmitReceipt:
        self.submitted.append(req)
        return _iso.SubmitReceipt(accepted=True, request_id=req.request_id, reason=None)

    def drain_events(self, *, max_events: int) -> list[Any]:
        return []

    def pool_health(self) -> _iso.PoolHealthSnapshot:
        return _iso.PoolHealthSnapshot(
            active_workers=1,
            queued_requests=0,
            degraded=False,
            fenced_bindings=0,
        )

    def poll_fd(self) -> int | None:
        return None

    def in_flight_bindings(self) -> frozenset[Any]:
        return frozenset()


def _make_reactor(
    tmp_path: Path,
    *,
    now: float = 100.0,
    loop_interval_s: float = 5.0,
    outbox_confirmed: bool = True,
) -> tuple[AgentReactor, _FakePort, _iso.BindingKey, BindingRuntimeState, list[float]]:
    clock = [now]
    scope = _s.current_process_scope()
    self_obs = _s.observe_process_identity(os.getpid())
    start_ticks = self_obs.stat.start_time_ticks if self_obs.stat is not None else 1
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize()
    rt_id = ident.runtime_id
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=rt_id, registry_revision=_k.Revision(0), now_iso=_NOW.isoformat()
    )
    ledger = CapacityLedger(paths, runtime_id=rt_id, runtime_generation=1)
    binding = ProjectBinding(
        project_id=_k.ProjectId("proj-c5"),
        shared_root=_SHARED_ROOT,
        machine_name=_k.MachineName("m1"),
        enabled=True,
        binding_generation=_BINDING_GEN,
        runtime_id=rt_id,
        runtime_root=str(paths.root),
    )
    entry = BindingRuntimeState(binding, validated_registry_rev=_k.Revision(1), local_wake_turn=1)
    entry.residency = "resident"
    entry.snapshot_instance_id = _INST_ID
    entry.snapshot_overdue = False
    entry.scope_vector_digest = _DIGEST_A
    entry.outbox_tail_confirmed = outbox_confirmed
    entry.outbox_revision = 1 if outbox_confirmed else None
    bk = entry.binding_key

    state = ReactorState(
        runtime_id=rt_id,
        instance_id=_INST_ID,
        startup_sequence=2,
        host_id=_k.HostId(scope.host_id),
        boot_id=_k.BootId(scope.boot_id),
        pid=os.getpid(),
        start_ticks=start_ticks,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        local_wake_turn=1,
        agent_mode="daemon",
        loop_interval_s=loop_interval_s,
        cold_census_complete=True,
    )
    state.bindings[bk] = entry
    ws = WorkingSetManager(state=state)
    ws.mark_lane_state(
        bk.project_id,
        QuiescenceLane.SCHEDULER,
        "active",
        scope_vector_digest=_DIGEST_A,
        now_mono=now,
    )
    port = _FakePort()
    lane = LocalCommitLane(ledger)
    dispatch = DispatchCoordinator(
        state=state,
        port=port,  # type: ignore[arg-type]
        commit_lane=lane,
    )
    dispatch.renewal_health = lambda _bk: SimpleNamespace(status="renewed")  # type: ignore[method-assign]
    reactor = AgentReactor(
        state=state,
        port=port,  # type: ignore[arg-type]
        commit_lane=lane,
        dispatch=dispatch,
        working_set=ws,
        clock_mono=lambda: clock[0],
        clock_wall=lambda: 1700000000.0,
    )
    reactor._last_res_obs_mono[bk] = now
    return reactor, port, bk, entry, clock


def _make_req_stub(
    bk: _iso.BindingKey,
    op_kind: _iso.OperationKind,
    payload: Any,
    *,
    req_hex: int = 1,
) -> Any:
    return SimpleNamespace(
        request_id=_k.RequestId(f"{req_hex:032x}"),
        tx_id=_k.TxId(f"{req_hex:032x}"),
        operation_kind=op_kind,
        binding_key=bk,
        payload=payload,
    )


def _make_event(
    req: Any,
    payload: Any,
    *,
    effect_status: _k.EffectStatus = _k.EffectStatus.PROVEN_NO_EFFECT,
    authority_status: _k.AuthorityStatus = _k.AuthorityStatus.CURRENT,
    reason: _k.ReasonRef | None = None,
) -> Any:
    return SimpleNamespace(
        request_id=req.request_id,
        tx_id=req.tx_id,
        operation_kind=req.operation_kind,
        binding_key=req.binding_key,
        authority_status=authority_status,
        effect_status=effect_status,
        reason=reason,
        payload=payload,
    )


# ---------------------------------------------------------------------------
# T2-P1-02 (reactor): continuation tracking, forwarding, and invalidation
# ---------------------------------------------------------------------------


def test_t2_p1_02_reactor_forwards_and_clears_scope_fence_continuation(tmp_path: Path) -> None:
    reactor, port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=10.0)
    reactor._obs_continuations[(bk, "scope_fence", None)] = ('{"after_key":"k-1"}', _DIGEST_A)
    errs: list[str] = []

    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    pending = reactor._dispatch.pending_and_inflight_port_requests()
    assert len(pending) == 1
    req1 = pending[0]
    assert req1.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
    assert req1.payload.scope_kind == "scope_fence"
    assert req1.payload.continuation_cursor == '{"after_key":"k-1"}'

    ev1 = _make_event(
        req1,
        _iso.ObserveScopeStateResponsePayload(
            scope_kind="scope_fence",
            verdict=_k.ProofVerdict.INCOMPLETE,
            scope_vector_digest=_DIGEST_A,
            continuation_cursor='{"after_key":"k-2"}',
            more=True,
        ),
    )
    reactor._observe_ws(ev1, clock[0])  # type: ignore[attr-defined]
    assert entry.scope_vector_digest == _DIGEST_A
    assert bk not in reactor._obs_fail_count
    assert bk not in reactor._obs_backoff_until
    assert reactor._obs_continuations[(bk, "scope_fence", None)] == ('{"after_key":"k-2"}', _DIGEST_A)

    reactor._obs_req_scopes[req1.request_id] = "scope_fence"
    ev2 = _make_event(
        req1,
        _iso.ObserveScopeStateResponsePayload(
            scope_kind="scope_fence",
            verdict=_k.ProofVerdict.VERIFIED,
            scope_vector_digest=_DIGEST_A,
            has_demand=True,
            quiescent=False,
        ),
    )
    reactor._observe_ws(ev2, clock[0])  # type: ignore[attr-defined]
    assert (bk, "scope_fence", None) not in reactor._obs_continuations


def test_t2_p1_02_reactor_forwards_and_invalidates_primary_demand_continuation(tmp_path: Path) -> None:
    reactor, _port, bk, _entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=10.0)
    _entry.primary_emptiness_proof = PrimaryEmptinessProof(bk, _k.Revision(1), 1, _DIGEST_A, clock[0], lane=_k.Lane.GPU)
    reactor._obs_continuations[(bk, "primary_demand", "gpu")] = ('{"after_key":"pd-1"}', _DIGEST_A)

    req_pd = _make_req_stub(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        _iso.ObserveScopeStateRequestPayload(
            "primary_demand",
            scope_keys=("gpu",),
            expected_vector_digest=_DIGEST_A,
            continuation_cursor='{"after_key":"pd-1"}',
        ),
        req_hex=1,
    )
    reactor._obs_req_lanes[req_pd.request_id] = "gpu"
    reactor._obs_req_scopes[req_pd.request_id] = "primary_demand"
    reactor._observe_ws(
        _make_event(
            req_pd,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=_k.ProofVerdict.INCOMPLETE,
                scope_vector_digest=_DIGEST_A,
                continuation_cursor='{"after_key":"pd-2"}',
                more=True,
            ),
        ),
        clock[0],
    )
    assert reactor._obs_continuations[(bk, "primary_demand", "gpu")] == ('{"after_key":"pd-2"}', _DIGEST_A)

    assert _entry.primary_emptiness_proof is None

    # Stale authority clears continuation.
    req_pd2 = _make_req_stub(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        _iso.ObserveScopeStateRequestPayload(
            "primary_demand",
            scope_keys=("gpu",),
            expected_vector_digest=_DIGEST_A,
            continuation_cursor='{"after_key":"pd-2"}',
        ),
        req_hex=2,
    )
    reactor._obs_req_lanes[req_pd2.request_id] = "gpu"
    reactor._obs_req_scopes[req_pd2.request_id] = "primary_demand"
    reactor._observe_ws(
        _make_event(
            req_pd2,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=_k.ProofVerdict.UNVERIFIED,
            ),
            authority_status=_k.AuthorityStatus.STALE_FENCED,
        ),
        clock[0],
    )
    assert (bk, "primary_demand", "gpu") not in reactor._obs_continuations


# ---------------------------------------------------------------------------
# T2-P1-06 (reactor): UNVERIFIED candidate responses must not starve ADV
# ---------------------------------------------------------------------------


def test_t2_p1_06_unverified_candidates_yield_to_obligation_step(tmp_path: Path) -> None:
    reactor, _port, bk, _entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=False)
    reactor._dispatch.can_observe_candidates = lambda: True  # type: ignore[method-assign]
    reactor._dispatch.free_local_capacity = lambda: ((0,), 0)  # type: ignore[method-assign]
    errs: list[str] = []

    # Tick 1: enqueues ObserveCandidates.
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    pending = list(reactor._dispatch.pending_and_inflight_port_requests())
    assert len(pending) == 1
    cand_req = pending[0]
    assert cand_req.operation_kind is _iso.OperationKind.OBSERVE_CANDIDATES

    # Worker responds UNVERIFIED (pending_writes).
    reactor._observe_ws(
        _make_event(
            cand_req,
            _iso.ObserveCandidatesResponsePayload(
                round_id=cand_req.payload.round_id,
                verdict=_k.ProofVerdict.UNVERIFIED,
            ),
            reason=_k.ReasonRef("ready", "pending_writes"),
        ),
        clock[0],
    )
    assert bk in reactor._cand_yield_for_adv
    assert (bk, "gpu") in reactor._cand_unverified_backoff

    # Clear queued candidate request so Tick 2 can enqueue the next operation.
    reactor._dispatch.queued_binding_keys_for_op = lambda _op: frozenset()  # type: ignore[method-assign]
    prev_ids = {r.request_id for r in reactor._dispatch.pending_and_inflight_port_requests()}

    # Tick 2: must yield to ADVANCE_OBLIGATION_STEP instead of repeating ObserveCandidates.
    clock[0] += 0.1
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    new_reqs = [r for r in reactor._dispatch.pending_and_inflight_port_requests() if r.request_id not in prev_ids]
    assert len(new_reqs) == 1
    assert new_reqs[0].operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP


def test_t2_p1_06_gather_maint_reason_without_task_id_yields_to_adv(tmp_path: Path) -> None:
    reactor, _port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=True)
    req = _make_req_stub(
        bk,
        _iso.OperationKind.OBSERVE_CANDIDATES,
        _iso.ObserveCandidatesRequestPayload(
            lane="gpu",
            admission_role="primary",
            round_id=_k.OperationId("rnd-1"),
            max_candidates=16,
        ),
        req_hex=1,
    )
    reactor._cand_req_lanes[req.request_id] = "gpu"
    reactor._cand_req_roles[req.request_id] = "primary"
    reactor._observe_ws(
        _make_event(
            req,
            _iso.ObserveCandidatesResponsePayload(
                round_id=req.payload.round_id,
                verdict=_k.ProofVerdict.VERIFIED,
                candidate_task_ids=(),
                gather_maintenance_task_id=None,
                gather_maintenance_reason="gather:needs_reconcile",
            ),
        ),
        clock[0],
    )
    assert entry.outbox_tail_confirmed is False
    assert bk in reactor._cand_yield_for_adv


def test_t2_p1_02_initial_scan_none_digest_resumes_continuation_without_livelock(tmp_path: Path) -> None:
    reactor, _port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0)
    entry.scope_vector_digest = None
    errs: list[str] = []

    # Tick 1: initial scope_fence observation on fresh binding (scope_vector_digest=None).
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    pending = list(reactor._dispatch.pending_and_inflight_port_requests())
    assert len(pending) == 1
    req1 = pending[0]
    assert req1.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
    assert req1.payload.scope_kind == "scope_fence"
    assert req1.payload.continuation_cursor is None

    # Worker returns INCOMPLETE with digest A and continuation cursor.
    reactor._observe_ws(
        _make_event(
            req1,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=_k.ProofVerdict.INCOMPLETE,
                scope_vector_digest=_DIGEST_A,
                continuation_cursor='{"after_key":"k-init-1"}',
                more=True,
            ),
        ),
        clock[0],
    )
    assert reactor._obs_continuations[(bk, "scope_fence", None)] == ('{"after_key":"k-init-1"}', _DIGEST_A)
    assert entry.scope_vector_digest is None

    # Tick 2: must resume with saved cursor instead of discarding it due to entry.scope_vector_digest being None.
    reactor._dispatch.queued_binding_keys_for_op = lambda _op: frozenset()  # type: ignore[method-assign]
    prev_ids = {r.request_id for r in reactor._dispatch.pending_and_inflight_port_requests()}
    clock[0] += 0.1
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    new_reqs = [r for r in reactor._dispatch.pending_and_inflight_port_requests() if r.request_id not in prev_ids]
    assert len(new_reqs) == 1
    req2 = new_reqs[0]
    assert req2.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
    assert req2.payload.continuation_cursor == '{"after_key":"k-init-1"}'
    assert req2.payload.expected_vector_digest == _DIGEST_A


def test_t2_p1_06_unverified_candidates_and_overdue_refresh_do_not_starve_adv(tmp_path: Path) -> None:
    reactor, _port, bk, _entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=False)
    reactor._dispatch.can_observe_candidates = lambda: True  # type: ignore[method-assign]
    reactor._dispatch.free_local_capacity = lambda: ((0,), 0)  # type: ignore[method-assign]
    errs: list[str] = []

    # Tick 1: enqueues ObserveCandidates.
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    cand_req = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
    assert cand_req.operation_kind is _iso.OperationKind.OBSERVE_CANDIDATES

    # Worker responds UNVERIFIED (pending_writes).
    reactor._observe_ws(
        _make_event(
            cand_req,
            _iso.ObserveCandidatesResponsePayload(
                round_id=cand_req.payload.round_id,
                verdict=_k.ProofVerdict.UNVERIFIED,
            ),
            reason=_k.ReasonRef("ready", "pending_writes"),
        ),
        clock[0],
    )
    assert bk in reactor._cand_yield_for_adv

    # Tick 2: age >= loop_interval_s (scope refresh is overdue), yet ADV MUST win ahead of refresh.
    reactor._dispatch.queued_binding_keys_for_op = lambda _op: frozenset()  # type: ignore[method-assign]
    prev_ids = {r.request_id for r in reactor._dispatch.pending_and_inflight_port_requests()}
    clock[0] += 10.0  # > loop_interval_s
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    new_reqs = [r for r in reactor._dispatch.pending_and_inflight_port_requests() if r.request_id not in prev_ids]
    assert len(new_reqs) == 1
    adv_req = new_reqs[0]
    assert adv_req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP

    # Settled ADV clears yield + backoff so candidate scheduling resumes afterward.
    reactor._observe_ws(
        _make_event(
            adv_req,
            _iso.AdvanceObligationStepResponsePayload(
                obligation_id=None,
                progress_scope=_k.ProgressScope.OUTBOX_DRAINED,
                wait_scope=None,
                next_cursor=None,
                more=False,
                idle_blocking=False,
            ),
        ),
        clock[0],
    )
    assert bk not in reactor._cand_yield_for_adv
    assert (bk, "gpu") not in reactor._cand_unverified_backoff

    prev_ids = {r.request_id for r in reactor._dispatch.pending_and_inflight_port_requests()}
    reactor._last_res_obs_mono[bk] = clock[0]
    clock[0] += 0.1
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    resumed = [r for r in reactor._dispatch.pending_and_inflight_port_requests() if r.request_id not in prev_ids]
    assert len(resumed) == 1
    assert resumed[0].operation_kind is _iso.OperationKind.OBSERVE_CANDIDATES


def test_t2_p1_02_worker_scope_fence_rejects_stale_cross_slice_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _FakeVerifier:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def capture_vector(self, *_a: Any, **_kw: Any) -> tuple[str, Any, Any]:
            return ("ok", SimpleNamespace(all_entries=lambda: ()), ())

        def finalize_proof(self, _vec: Any) -> Any:
            return SimpleNamespace(
                verdict=_k.ProofVerdict.VERIFIED,
                proof=SimpleNamespace(proof_digest=_DIGEST_B),
                envelope=SimpleNamespace(reason=None),
            )

    class _FakeEngine:
        def probe_quiescence(self, mv, mode="normal", continuation=None, **_kw):  # type: ignore[no-untyped-def]
            return SimpleNamespace(
                coverage=SimpleNamespace(state=_pj.CoverageState.VERIFIED),
                coverage_proof=SimpleNamespace(proof_digest=_DIGEST_B),
                has_primary_demand=False,
                quiescent=True,
                next_continuation=None,
            )

    monkeypatch.setattr(_pj, "CoverageVerifier", _FakeVerifier)
    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: _fake_machine_view())
    monkeypatch.setattr(_worker, "_discover_gather_maintenance_task_id", lambda _ctx, _mv: None)
    monkeypatch.setattr(_worker, "_read_outbox_revision_bounded", lambda _ctx: 9)
    monkeypatch.setattr(_worker, "_make_queue_engine", lambda _ctx: _FakeEngine())

    env = SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(
            scope_kind="scope_fence",
            expected_vector_digest=_DIGEST_A,
            continuation_cursor='{"after_key":"k-1"}',
        )
    )
    res = _worker._handle_observe_scope(_make_fake_ctx(tmp_path), env, _budget())  # type: ignore[arg-type]
    assert res.payload.verdict is _k.ProofVerdict.UNVERIFIED
    assert res.payload.continuation_cursor is None
    assert res.payload.more is False
    assert res.reason is not None and res.reason.code == "stale_scope_vector"


def test_t2_p1_02_refresh_digest_change_resumes_continuation_without_livelock(tmp_path: Path) -> None:
    reactor, _port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0)
    assert entry.scope_vector_digest == _DIGEST_A
    errs: list[str] = []

    # Tick 1: overdue refresh starts while cached digest is A.
    clock[0] += 10.0
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    req1 = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
    assert req1.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
    assert req1.payload.scope_kind == "scope_fence"

    # Worker responds INCOMPLETE with NEW catalog digest B (index changed from A -> B).
    reactor._observe_ws(
        _make_event(
            req1,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=_k.ProofVerdict.INCOMPLETE,
                scope_vector_digest=_DIGEST_B,
                continuation_cursor='{"after_key":"k-refresh-1"}',
                more=True,
            ),
        ),
        clock[0],
    )
    assert entry.scope_vector_digest == _DIGEST_A  # Not yet replaced until terminal VERIFIED.
    assert reactor._obs_continuations[(bk, "scope_fence", None)] == ('{"after_key":"k-refresh-1"}', _DIGEST_B)

    # Tick 2: MUST resume with saved cursor and expected_vector_digest=B (NOT drop it due to B != A).
    reactor._dispatch.queued_binding_keys_for_op = lambda _op: frozenset()  # type: ignore[method-assign]
    prev_ids = {r.request_id for r in reactor._dispatch.pending_and_inflight_port_requests()}
    clock[0] += 0.1
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    new_reqs = [r for r in reactor._dispatch.pending_and_inflight_port_requests() if r.request_id not in prev_ids]
    assert len(new_reqs) == 1
    req2 = new_reqs[0]
    assert req2.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
    assert req2.payload.continuation_cursor == '{"after_key":"k-refresh-1"}'
    assert req2.payload.expected_vector_digest == _DIGEST_B

    # Terminal VERIFIED clears continuation.
    reactor._observe_ws(
        _make_event(
            req2,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=_k.ProofVerdict.VERIFIED,
                scope_vector_digest=_DIGEST_B,
                has_demand=True,
                quiescent=False,
            ),
        ),
        clock[0],
    )
    assert (bk, "scope_fence", None) not in reactor._obs_continuations


def test_t2_p1_02_worker_scope_fence_validates_catalog_digest_not_probe_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _FakeVerifier:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def capture_vector(self, *_a: Any, **_kw: Any) -> tuple[str, Any, Any]:
            return ("ok", SimpleNamespace(all_entries=lambda: ()), ())

        def finalize_proof(self, _vec: Any) -> Any:
            return SimpleNamespace(
                verdict=_k.ProofVerdict.VERIFIED,
                proof=SimpleNamespace(proof_digest=_DIGEST_A),  # catalog digest stays A
                envelope=SimpleNamespace(reason=None),
            )

    class _FakeEngine:
        def probe_quiescence(self, mv, mode="normal", continuation=None, **_kw):  # type: ignore[no-untyped-def]
            if continuation is None:
                return SimpleNamespace(
                    coverage=SimpleNamespace(state=_pj.CoverageState.UNVERIFIED),
                    coverage_proof=None,
                    has_primary_demand=False,
                    quiescent=False,
                    next_continuation={"lane": "gpu", "after_key": "k-1"},
                )
            return SimpleNamespace(
                coverage=SimpleNamespace(state=_pj.CoverageState.VERIFIED),
                coverage_proof=SimpleNamespace(proof_digest=_DIGEST_B),  # combined proof digest is B != A
                has_primary_demand=False,
                quiescent=True,
                next_continuation=None,
            )

    monkeypatch.setattr(_pj, "CoverageVerifier", _FakeVerifier)
    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: _fake_machine_view())
    monkeypatch.setattr(_worker, "_discover_gather_maintenance_task_id", lambda _ctx, _mv: None)
    monkeypatch.setattr(_worker, "_read_outbox_revision_bounded", lambda _ctx: 9)
    monkeypatch.setattr(_worker, "_make_queue_engine", lambda _ctx: _FakeEngine())

    ctx = _make_fake_ctx(tmp_path)
    res1 = _worker._handle_observe_scope(ctx, _make_scope_envelope("scope_fence"), _budget())
    assert res1.payload.verdict is _k.ProofVerdict.INCOMPLETE
    assert res1.payload.scope_vector_digest == _DIGEST_A

    env2 = SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(
            scope_kind="scope_fence",
            expected_vector_digest=res1.payload.scope_vector_digest,
            continuation_cursor=res1.payload.continuation_cursor,
        )
    )
    res2 = _worker._handle_observe_scope(ctx, env2, _budget())  # type: ignore[arg-type]
    assert res2.payload.verdict is _k.ProofVerdict.VERIFIED
    assert res2.payload.scope_vector_digest == _DIGEST_B
    assert res2.payload.quiescent is True


def test_t2_p1_06_multistep_adv_keeps_yielding_across_overdue_refreshes(tmp_path: Path) -> None:
    reactor, _port, bk, _entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=False)
    reactor._cand_yield_for_adv.add(bk)
    errs: list[str] = []

    # Step 1: ADV wins ahead of overdue scope refresh (age >= loop_interval_s).
    clock[0] += 10.0
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    adv1 = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
    assert adv1.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP

    # ADV returns more=True -> MUST remain yielded for next ADV step.
    reactor._observe_ws(
        _make_event(
            adv1,
            _iso.AdvanceObligationStepResponsePayload(
                obligation_id=None,
                progress_scope=_k.ProgressScope.SHARED,
                wait_scope=None,
                next_cursor="c-1",
                more=True,
                idle_blocking=False,
            ),
        ),
        clock[0],
    )
    assert bk in reactor._cand_yield_for_adv

    # Step 2: still overdue, still enqueues ADV (not starved by refresh).
    reactor._dispatch.queued_binding_keys_for_op = lambda _op: frozenset()  # type: ignore[method-assign]
    prev_ids = {r.request_id for r in reactor._dispatch.pending_and_inflight_port_requests()}
    clock[0] += 10.0
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    new_reqs = [r for r in reactor._dispatch.pending_and_inflight_port_requests() if r.request_id not in prev_ids]
    assert len(new_reqs) == 1
    adv2 = new_reqs[0]
    assert adv2.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP

    # Settled ADV clears yield flag.
    reactor._observe_ws(
        _make_event(
            adv2,
            _iso.AdvanceObligationStepResponsePayload(
                obligation_id=None,
                progress_scope=_k.ProgressScope.OUTBOX_DRAINED,
                wait_scope=None,
                next_cursor=None,
                more=False,
                idle_blocking=False,
            ),
        ),
        clock[0],
    )
    assert bk not in reactor._cand_yield_for_adv


@pytest.mark.parametrize("free_gpus", [(), (2,)])
def test_resident_quiescent_refreshes_scope_and_discovers_remote_cleanup(
    tmp_path: Path, free_gpus: tuple[int, ...]
) -> None:
    """Resident binding with AUTHORITY active + SCHEDULER quiescent must still refresh scope_fence and advance ADV."""
    reactor, _port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=True)
    entry.outbox_revision = 0
    reactor._working_set.mark_lane_state(
        bk.project_id, QuiescenceLane.SCHEDULER, "quiescent", scope_vector_digest=_DIGEST_A, now_mono=clock[0]
    )
    reactor._working_set.mark_lane_state(bk.project_id, QuiescenceLane.AUTHORITY, "active", now_mono=clock[0])
    reactor._last_res_obs_mono[bk] = clock[0]
    reactor._dispatch.can_observe_candidates = lambda: True  # type: ignore[method-assign]
    reactor._dispatch.free_local_capacity = lambda: (free_gpus, 1)  # type: ignore[method-assign]
    errs: list[str] = []

    # Before loop_interval_s elapses, no redundant probe is enqueued.
    clock[0] += 2.0
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    assert list(reactor._dispatch.pending_and_inflight_port_requests()) == []

    # A real queued attempt observation in _port_q must NOT block periodic scope_fence refresh.
    att_req = reactor._dispatch.build_port_request(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        _iso.ObserveScopeStateRequestPayload("attempt", task_id=_k.TaskId("0123456789ab")),
    )
    reactor._dispatch.queue_port_request(att_req)

    # Once loop_interval_s elapses (with no capacity change or terminal commit), scope_fence MUST be enqueued.
    clock[0] += 3.5
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    queued = list(reactor._dispatch.pending_and_inflight_port_requests())
    scope_reqs = [
        r
        for r in queued
        if r.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
        and isinstance(r.payload, _iso.ObserveScopeStateRequestPayload)
        and r.payload.scope_kind == "scope_fence"
    ]
    assert len(scope_reqs) == 1
    obs_req = scope_reqs[0]

    # Drain real queue as if dispatched, then deliver quiescent=True + bumped outbox_revision=2.
    reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]
    reactor._observe_ws(
        _make_event(
            obs_req,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=_k.ProofVerdict.VERIFIED,
                scope_vector_digest=_DIGEST_A,
                has_demand=False,
                quiescent=True,
                outbox_revision=2,
            ),
        ),
        clock[0],
    )
    assert entry.outbox_tail_confirmed is False
    assert entry.outbox_revision is None
    assert entry.lane_states[QuiescenceLane.SCHEDULER].state == "quiescent"
    assert entry.lane_states[QuiescenceLane.OBLIGATIONS].state == "active"

    # Next tick MUST enqueue ADVANCE_OBLIGATION_STEP immediately via real queue.
    clock[0] += 0.1
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    adv_reqs = list(reactor._dispatch.pending_and_inflight_port_requests())
    assert len(adv_reqs) == 1
    adv_req = adv_reqs[0]
    assert adv_req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP
    reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]

    # Worker returns LOCAL_BLOCKER with empty expected_attempt_ids (absence-attestation machine).
    intent = _iso.LocalCleanupIntent(
        obligation_id=_k.OperationId("cleanup-k4wnaycgssmg"),
        task_id=_k.TaskId("k4wnaycgssmg"),
        cleanup_revision=_k.Revision(7),
        required_local_machine=_k.MachineName("m1"),
        expected_attempt_ids=(),
        shared_proof_kind="task_cleanup_plan",
        shared_proof_ref="blobs/plan.json",
        shared_proof_digest=_DIGEST_B,
    )
    adv_ev = _make_event(
        adv_req,
        _iso.AdvanceObligationStepResponsePayload(
            obligation_id=intent.obligation_id,
            progress_scope=_k.ProgressScope.NONE,
            wait_scope=_k.WaitScope.LOCAL_BLOCKER,
            next_cursor=None,
            more=True,
            idle_blocking=True,
            local_cleanup_intent=intent,
            outbox_revision=2,
        ),
    )
    reactor._dispatch._on_obligation(adv_ev, SimpleNamespace(ack_key=None), clock[0])  # type: ignore[arg-type,attr-defined]
    reactor._observe_ws(adv_ev, clock[0])
    ck = next(k for k in reactor._state.pending_local_cleanups if k.obligation_id == intent.obligation_id)

    # Simulate local absence attestation -> pinned cleanup ACK request -> shared ack committed.
    from qqtools.plugins.qexp.execution import ports as _ep

    dom_ack = _ep.LocalCleanupAckEvidence(
        obligation_id=intent.obligation_id,
        task_id=intent.task_id,
        cleanup_revision=intent.cleanup_revision,
        machine_name=intent.required_local_machine,
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-absence-1",
        receipt_digest=_DIGEST_B,
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(),
        completed_at=_NOW.isoformat().replace("+00:00", "Z"),
    )
    reactor._dispatch._dom_acks[ck] = dom_ack  # type: ignore[attr-defined]
    reactor._state.pending_local_cleanups[ck].stage = "receipt_committed"
    reactor._state.pending_local_cleanups[ck].defer_until_mono = 0.0
    acks = reactor._dispatch._step_cleanups(clock[0], errs)  # type: ignore[attr-defined]
    assert len(acks) == 1
    _, ack_req, ack_key = acks[0]
    assert ack_key == ck
    assert ack_req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP
    assert len(ack_req.payload.completed_local_cleanup_acks) == 1

    ack_ev = _make_event(
        ack_req,
        _iso.AdvanceObligationStepResponsePayload(
            obligation_id=intent.obligation_id,
            progress_scope=_k.ProgressScope.SHARED,
            wait_scope=_k.WaitScope.PEER_LOCAL,
            next_cursor=None,
            more=False,
            idle_blocking=False,
            outbox_revision=3,
        ),
        effect_status=_k.EffectStatus.COMMITTED,
    )
    reactor._dispatch._on_obligation(ack_ev, SimpleNamespace(ack_key=ck), clock[0])  # type: ignore[arg-type,attr-defined]
    assert reactor._state.pending_local_cleanups[ck].stage == "ack_committed_retiring"


def test_resident_quiescent_refresh_respects_backoff_busy_and_continuation(tmp_path: Path) -> None:
    reactor, port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=True)
    entry.outbox_revision = 0
    reactor._working_set.mark_lane_state(
        bk.project_id, QuiescenceLane.SCHEDULER, "quiescent", scope_vector_digest=_DIGEST_A, now_mono=clock[0]
    )
    reactor._last_res_obs_mono[bk] = clock[0]
    reactor._dispatch.can_observe_candidates = lambda: True  # type: ignore[method-assign]
    reactor._dispatch.free_local_capacity = lambda: ((0,), 1)  # type: ignore[method-assign]
    errs: list[str] = []

    # Backoff suppresses quiescent refresh until deadline passes.
    reactor._obs_backoff_until[bk] = clock[0] + 10.0
    clock[0] += 6.0
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    assert list(reactor._dispatch.pending_and_inflight_port_requests()) == []

    # Busy binding also suppresses quiescent refresh.
    clock[0] += 5.0
    port.in_flight_bindings = lambda: frozenset({bk})  # type: ignore[method-assign]
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    assert list(reactor._dispatch.pending_and_inflight_port_requests()) == []

    # Once clear, scope_fence fires; INCOMPLETE with outbox_revision change MUST NOT preempt page 2 continuation.
    port.in_flight_bindings = lambda: frozenset()  # type: ignore[method-assign]
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    req1 = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
    reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]
    reactor._observe_ws(
        _make_event(
            req1,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=_k.ProofVerdict.INCOMPLETE,
                scope_vector_digest=_DIGEST_B,
                continuation_cursor='{"after_key":"k-q-1"}',
                more=True,
                outbox_revision=2,
            ),
        ),
        clock[0],
    )
    assert entry.outbox_tail_confirmed is False

    clock[0] += 0.1
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    req2 = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
    reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]
    assert req2.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE
    assert req2.payload.continuation_cursor == '{"after_key":"k-q-1"}'

    # Final VERIFIED completes with digest change (A -> B) AND scheduler turning active: ADV MUST still get priority!
    reactor._observe_ws(
        _make_event(
            req2,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=_k.ProofVerdict.VERIFIED,
                scope_vector_digest=_DIGEST_B,
                has_demand=True,
                quiescent=False,
                more=False,
                outbox_revision=2,
            ),
        ),
        clock[0],
    )
    clock[0] += 0.1
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    req3 = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
    assert req3.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP


def test_adv_retry_backoff_and_backlog_do_not_starve_candidates_or_scope(tmp_path: Path) -> None:
    """Persistent ADV RETRY_BACKOFF or BUDGET_EXHAUSTED must not starve ObserveCandidates or ObserveScopeState."""
    reactor, _port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=True)
    entry.outbox_revision = 0
    reactor._dispatch.can_observe_candidates = lambda: True  # type: ignore[method-assign]
    reactor._dispatch.free_local_capacity = lambda: ((0,), 0)  # type: ignore[method-assign]
    reactor._last_res_obs_mono[bk] = clock[0]
    errs: list[str] = []

    # Outbox revision changes from 0 -> 2 on a VERIFIED scope_fence while scheduler is active.
    obs_req = _make_req_stub(
        bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, _iso.ObserveScopeStateRequestPayload("scope_fence"), req_hex=1
    )
    reactor._observe_ws(
        _make_event(
            obs_req,
            _iso.ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=_k.ProofVerdict.VERIFIED,
                scope_vector_digest=_DIGEST_A,
                has_demand=True,
                quiescent=False,
                outbox_revision=2,
            ),
        ),
        clock[0],
    )

    # First tick gives ADV bounded priority, then ADV returns RETRY_BACKOFF with no progress.
    seen_ops: list[_iso.OperationKind] = []
    for _ in range(16):
        clock[0] += 0.5
        reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
        reqs = list(reactor._dispatch.pending_and_inflight_port_requests())
        if not reqs:
            continue
        reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]
        for req in reqs:
            seen_ops.append(req.operation_kind)
            if req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP:
                reactor._observe_ws(
                    _make_event(
                        req,
                        _iso.AdvanceObligationStepResponsePayload(
                            obligation_id=_k.OperationId("obl-1"),
                            progress_scope=_k.ProgressScope.NONE,
                            wait_scope=_k.WaitScope.RETRY_BACKOFF,
                            next_cursor=None,
                            more=False,
                            idle_blocking=True,
                            outbox_revision=2,
                        ),
                    ),
                    clock[0],
                )
            elif req.operation_kind is _iso.OperationKind.OBSERVE_CANDIDATES:
                reactor._observe_ws(
                    _make_event(
                        req,
                        _iso.ObserveCandidatesResponsePayload(
                            round_id=req.payload.round_id,
                            verdict=_k.ProofVerdict.VERIFIED,
                            candidate_task_ids=(),
                        ),
                    ),
                    clock[0],
                )
            elif req.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE:
                scope_kind = req.payload.scope_kind
                reactor._observe_ws(
                    _make_event(
                        req,
                        _iso.ObserveScopeStateResponsePayload(
                            scope_kind=scope_kind,
                            verdict=_k.ProofVerdict.VERIFIED,
                            scope_vector_digest=_DIGEST_A,
                            has_demand=(scope_kind != "primary_demand"),
                            quiescent=(None if scope_kind == "primary_demand" else False),
                            outbox_revision=2,
                        ),
                    ),
                    clock[0],
                )

    assert seen_ops[0] is _iso.OperationKind.ADVANCE_OBLIGATION_STEP
    assert _iso.OperationKind.OBSERVE_CANDIDATES in seen_ops
    assert _iso.OperationKind.OBSERVE_SCOPE_STATE in seen_ops

    # Persistent BUDGET_EXHAUSTED with _cand_yield_for_adv also yields fairly after bounded consecutive ADV steps.
    reactor._cand_yield_for_adv.add(bk)
    reactor._adv_wait_backoff_until.pop(bk, None)
    budget_ops: list[_iso.OperationKind] = []
    for _ in range(8):
        clock[0] += 1.0
        reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
        req = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
        budget_ops.append(req.operation_kind)
        reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]
        if req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP:
            reactor._observe_ws(
                _make_event(
                    req,
                    _iso.AdvanceObligationStepResponsePayload(
                        obligation_id=_k.OperationId("obl-1"),
                        progress_scope=_k.ProgressScope.NONE,
                        wait_scope=_k.WaitScope.BUDGET_EXHAUSTED,
                        next_cursor="c-1",
                        more=True,
                        idle_blocking=True,
                        outbox_revision=2,
                    ),
                ),
                clock[0],
            )
        elif req.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE:
            reactor._observe_ws(
                _make_event(
                    req,
                    _iso.ObserveScopeStateResponsePayload(
                        scope_kind="scope_fence",
                        verdict=_k.ProofVerdict.VERIFIED,
                        scope_vector_digest=_DIGEST_A,
                        has_demand=True,
                        quiescent=False,
                        outbox_revision=2,
                    ),
                ),
                clock[0],
            )
    assert _iso.OperationKind.ADVANCE_OBLIGATION_STEP in budget_ops
    assert any(op is not _iso.OperationKind.ADVANCE_OBLIGATION_STEP for op in budget_ops)


def test_pinned_cleanup_ack_not_starved_by_quiescent_refresh_under_real_arbiter(tmp_path: Path) -> None:
    """Under real ProjectArbiter + snapshots + renewals + quiescent refresh, ready pinned ACK must dispatch and retire."""
    from qqtools.plugins.qexp.execution import ports as _ep

    clock = [100.0]
    scope = _s.current_process_scope()
    self_obs = _s.observe_process_identity(os.getpid())
    start_ticks = self_obs.stat.start_time_ticks if self_obs.stat is not None else 1
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize()
    rt_id = ident.runtime_id
    AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=rt_id, registry_revision=_k.Revision(0), now_iso=_NOW.isoformat()
    )
    ledger = CapacityLedger(paths, runtime_id=rt_id, runtime_generation=1)
    binding = ProjectBinding(
        project_id=_k.ProjectId("proj-ack-fair"),
        shared_root=_SHARED_ROOT,
        machine_name=_k.MachineName("m1"),
        enabled=True,
        binding_generation=_BINDING_GEN,
        runtime_id=rt_id,
        runtime_root=str(paths.root),
    )
    entry = BindingRuntimeState(binding, validated_registry_rev=_k.Revision(1), local_wake_turn=1)
    entry.residency = "resident"
    entry.snapshot_instance_id = _INST_ID
    entry.snapshot_overdue = False
    entry.scope_vector_digest = _DIGEST_A
    entry.outbox_tail_confirmed = True
    entry.outbox_revision = 0
    bk = entry.binding_key

    state = ReactorState(
        runtime_id=rt_id,
        instance_id=_INST_ID,
        startup_sequence=2,
        host_id=_k.HostId(scope.host_id),
        boot_id=_k.BootId(scope.boot_id),
        pid=os.getpid(),
        start_ticks=start_ticks,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        local_wake_turn=1,
        agent_mode="daemon",
        loop_interval_s=0.25,
        cold_census_complete=True,
    )
    state.bindings[bk] = entry
    ws = WorkingSetManager(state=state)
    ws.mark_lane_state(
        bk.project_id, QuiescenceLane.SCHEDULER, "quiescent", scope_vector_digest=_DIGEST_A, now_mono=clock[0]
    )
    ws.mark_lane_state(bk.project_id, QuiescenceLane.AUTHORITY, "active", now_mono=clock[0])

    # Simulated port with 150ms completion latency (Astra Round 2 repro conditions).
    class _LatencyPort:
        def __init__(self) -> None:
            self.inflight: dict[_k.RequestId, tuple[float, _iso.PortRequest[Any]]] = {}
            self.submitted_ops: list[tuple[_iso.OperationKind, bool]] = []

        def in_flight_bindings(self) -> frozenset[_iso.BindingKey]:
            return frozenset(req.binding_key for _, req in self.inflight.values())

        def health_snapshot(self, *, now_mono: float) -> Any:
            return SimpleNamespace(free_slot_count=max(0, 4 - len(self.inflight)), envelope="healthy")

        def submit(self, req: _iso.PortRequest[Any], *, gate_token: Any = None) -> None:
            assert req.binding_key not in self.in_flight_bindings()
            is_ack = (
                req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP
                and isinstance(req.payload, _iso.AdvanceObligationStepRequestPayload)
                and bool(req.payload.completed_local_cleanup_acks)
            )
            self.submitted_ops.append((req.operation_kind, is_ack))
            self.inflight[req.request_id] = (clock[0] + 0.15, req)

        def poll(self, *, now_mono: float, max_events: int = 64) -> tuple[_iso.PortEvent[Any], ...]:
            ready = [rid for rid, (done_at, _) in self.inflight.items() if now_mono >= done_at]
            out: list[_iso.PortEvent[Any]] = []
            for rid in ready[:max_events]:
                _, req = self.inflight.pop(rid)
                op = req.operation_kind
                if op is _iso.OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
                    pl: Any = _iso.ValidateAndRenewRegistrationResponsePayload(
                        action="renew",
                        machine_name=_k.MachineName("m1"),
                        registration_gen=bk.binding_gen,
                        registration_revision=_k.Revision(2),
                        eligible=True,
                    )
                    eff = _k.EffectStatus.COMMITTED
                elif op is _iso.OperationKind.PUBLISH_MACHINE_SNAPSHOT:
                    pl = _iso.PublishMachineSnapshotResponsePayload(
                        machine_name=_k.MachineName("m1"),
                        accepted_snapshot_seq=req.payload.snapshot_seq,
                    )
                    eff = _k.EffectStatus.COMMITTED
                elif op is _iso.OperationKind.OBSERVE_SCOPE_STATE:
                    pl = _iso.ObserveScopeStateResponsePayload(
                        scope_kind="scope_fence",
                        verdict=_k.ProofVerdict.VERIFIED,
                        scope_vector_digest=_DIGEST_A,
                        has_demand=False,
                        quiescent=True,
                        outbox_revision=2,
                    )
                    eff = _k.EffectStatus.PROVEN_NO_EFFECT
                else:
                    pl = _iso.AdvanceObligationStepResponsePayload(
                        obligation_id=_k.OperationId("cleanup-k4wnaycgssmg"),
                        progress_scope=_k.ProgressScope.SHARED,
                        wait_scope=_k.WaitScope.PEER_LOCAL,
                        next_cursor=None,
                        more=False,
                        idle_blocking=False,
                        outbox_revision=3,
                    )
                    eff = _k.EffectStatus.COMMITTED
                out.append(
                    _iso.PortEvent(
                        request_id=req.request_id,
                        tx_id=req.tx_id,
                        operation_kind=op,
                        binding_key=req.binding_key,
                        registry_revision=req.registry_revision,
                        executor_epoch=_k.Epoch(1),
                        effect_status=eff,
                        authority_status=_k.AuthorityStatus.CURRENT,
                        reason=None,
                        worker_slot=0,
                        latency_ms=150.0,
                        payload=pl,
                    )
                )
            return tuple(out)

        def poll_interests(self) -> tuple[Any, ...]:
            return ()

    class _RetireSupervisor:
        is_startup_complete = True

        def __init__(self) -> None:
            self.retire_calls = 0

        def step_local_safety_path(self, _budget: Any) -> Any:
            return None

        def step_sync_and_reconcile(self, _budget: Any, **_kw: Any) -> Any:
            return SimpleNamespace(completions_applied=0, cleanups_advanced=0)

        def quiescence_summary(self, *, project_id: Any = None) -> Any:
            return SimpleNamespace(quiescent=False)

        def preauth_resumable_claims(self) -> tuple[Any, ...]:
            return ()

        def pending_operation_bound_cleanups(self) -> tuple[Any, ...]:
            return ()

        def advance_local_cleanup_intent(self, *_a: Any, shared_ack_committed: bool = False, **_kw: Any) -> Any:
            if shared_ack_committed:
                self.retire_calls += 1
                return _ep.CleanupPendingProgress(detail="retired", remaining_acquisition_ids=())
            raise AssertionError("unexpected non-retiring cleanup call")

    port = _LatencyPort()
    sup = _RetireSupervisor()
    lane = LocalCommitLane(ledger)
    dispatch = DispatchCoordinator(
        state=state,
        port=port,  # type: ignore[arg-type]
        commit_lane=lane,
        supervisor=sup,  # type: ignore[arg-type]
        machine_name=_k.MachineName("m1"),
        clock_mono=lambda: clock[0],
        clock_utc_fn=lambda: _NOW.isoformat().replace("+00:00", "Z"),
    )
    dispatch._sync_roster()
    dispatch._rhealth[bk].status = "renewed"
    dispatch._rhealth[bk].last_renewed_mono = clock[0] - 0.25
    dispatch._snaps[bk].due = clock[0]

    intent = _iso.LocalCleanupIntent(
        obligation_id=_k.OperationId("cleanup-k4wnaycgssmg"),
        task_id=_k.TaskId("k4wnaycgssmg"),
        cleanup_revision=_k.Revision(7),
        required_local_machine=_k.MachineName("m1"),
        expected_attempt_ids=(),
        shared_proof_kind="task_cleanup_plan",
        shared_proof_ref="blobs/plan.json",
        shared_proof_digest=_DIGEST_B,
    )
    ck = LocalCleanupKey(bk, intent.obligation_id, intent.task_id, intent.cleanup_revision)
    dom_ack = _ep.LocalCleanupAckEvidence(
        obligation_id=intent.obligation_id,
        task_id=intent.task_id,
        cleanup_revision=intent.cleanup_revision,
        machine_name=intent.required_local_machine,
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-absence-real-1",
        receipt_digest=_DIGEST_B,
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(),
        completed_at=_NOW.isoformat().replace("+00:00", "Z"),
    )
    state.pending_local_cleanups[ck] = PendingLocalCleanup(ck, intent, stage="receipt_committed")
    dispatch._dom_acks[ck] = dom_ack

    reactor = AgentReactor(
        state=state,
        port=port,  # type: ignore[arg-type]
        commit_lane=lane,
        dispatch=dispatch,
        working_set=ws,
        supervisor=sup,  # type: ignore[arg-type]
        clock_mono=lambda: clock[0],
        clock_wall=lambda: 1_766_365_200.0 + clock[0],
    )
    reactor._last_res_obs_mono[bk] = clock[0] - 0.30

    saw_in_flight = False
    try:
        for _ in range(25):
            errs: list[str] = []
            reactor._phase0(clock[0], 1_766_365_200.0 + clock[0], errs)
            reactor._phase2(clock[0], 1_766_365_200.0 + clock[0], errs)
            pending_item = state.pending_local_cleanups.get(ck)
            if pending_item is not None and pending_item.stage == "ack_in_flight":
                saw_in_flight = True
            if ck not in state.pending_local_cleanups:
                break
            clock[0] += 0.16
    finally:
        reactor.close()
        lane.stop(join_timeout_s=1.0)

    assert saw_in_flight is True
    assert any(is_ack for _, is_ack in port.submitted_ops)
    assert ck not in state.pending_local_cleanups
    assert sup.retire_calls == 1


def test_queued_scope_continuation_not_preempted_and_continuous_candidates_yield_to_adv(tmp_path: Path) -> None:
    """Queued scope continuation must not be preempted by ADV fallback, and continuous INCOMPLETE candidates yield."""
    reactor, _port, bk, entry, clock = _make_reactor(tmp_path, now=100.0, loop_interval_s=5.0, outbox_confirmed=False)
    reactor._dispatch.can_observe_candidates = lambda: True  # type: ignore[method-assign]
    reactor._dispatch.free_local_capacity = lambda: ((0,), 0)  # type: ignore[method-assign]
    reactor._last_res_obs_mono[bk] = clock[0]
    errs: list[str] = []

    # 1. With has_scope_cont=True AND the continuation already queued in _port_q, neither candidates nor ADV fallback enqueues.
    reactor._obs_continuations[(bk, "scope_fence", None)] = ('{"after_key":"k-queued"}', _DIGEST_A)
    cont_req = reactor._dispatch.build_port_request(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        _iso.ObserveScopeStateRequestPayload("scope_fence", continuation_cursor='{"after_key":"k-queued"}'),
    )
    reactor._dispatch.queue_port_request(cont_req)
    reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
    queued = list(reactor._dispatch.pending_and_inflight_port_requests())
    assert [r.operation_kind for r in queued] == [_iso.OperationKind.OBSERVE_SCOPE_STATE]

    # Clear continuation and queue to test continuous INCOMPLETE candidate pagination fairness.
    reactor._obs_continuations.pop((bk, "scope_fence", None), None)
    reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]

    # 2. Continuous INCOMPLETE ObserveCandidates with need_adv=True must yield to ADV within bounded turns.
    ops: list[_iso.OperationKind] = []
    for idx in range(8):
        clock[0] += 0.1
        reactor._enqueue_cold_probes(clock[0], errs)  # type: ignore[attr-defined]
        req = list(reactor._dispatch.pending_and_inflight_port_requests())[0]
        ops.append(req.operation_kind)
        reactor._dispatch._port_q.clear()  # type: ignore[attr-defined]
        if req.operation_kind is _iso.OperationKind.OBSERVE_CANDIDATES:
            reactor._observe_ws(
                _make_event(
                    req,
                    _iso.ObserveCandidatesResponsePayload(
                        round_id=req.payload.round_id,
                        verdict=_k.ProofVerdict.INCOMPLETE,
                        candidate_task_ids=(),
                        continuation_cursor=f'{{"page":{idx + 1}}}',
                        more=True,
                    ),
                ),
                clock[0],
            )
        elif req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP:
            reactor._observe_ws(
                _make_event(
                    req,
                    _iso.AdvanceObligationStepResponsePayload(
                        obligation_id=_k.OperationId("obl-1"),
                        progress_scope=_k.ProgressScope.SHARED,
                        wait_scope=_k.WaitScope.BUDGET_EXHAUSTED,
                        next_cursor="c-1",
                        more=True,
                        idle_blocking=True,
                        outbox_revision=2,
                    ),
                ),
                clock[0],
            )
    assert _iso.OperationKind.OBSERVE_CANDIDATES in ops
    assert _iso.OperationKind.ADVANCE_OBLIGATION_STEP in ops
