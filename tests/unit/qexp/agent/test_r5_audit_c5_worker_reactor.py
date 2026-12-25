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
from qqtools.plugins.qexp.agent.state import BindingRuntimeState, QuiescenceLane, ReactorState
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
