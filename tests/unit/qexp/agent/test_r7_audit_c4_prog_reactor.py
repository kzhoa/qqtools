"""Regression tests for Round-7 Track-2 P1-1 (progress terminal rejections) and P1-2 (reactor budget)."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import machine as _m
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.agent import dispatch as _dp
from qqtools.plugins.qexp.agent import local_lanes as _ll
from qqtools.plugins.qexp.agent import progress_mailbox as _pm
from qqtools.plugins.qexp.agent import reactor as _rx
from qqtools.plugins.qexp.agent import state as _st
from qqtools.plugins.qexp.app.progress import projector as _proj
from qqtools.plugins.qexp.entry import worker as _ew
from qqtools.plugins.qexp.isolation import worker as _iw

_RUNTIME_ID = _k.RuntimeId("a" * 64)
_INSTANCE_ID = _k.InstanceId("b" * 32)
_HOST_ID = _k.HostId("host-r7-c4")
_BOOT_ID = _k.BootId("550e8400-e29b-41d4-a716-446655440000")
_PROJ_ID = _k.ProjectId("proj-r7-c4")
_REG_GEN = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d01")
_MACHINE = _k.MachineName("m-r7-c4")
_TASK_ID = _k.TaskId("000000000042")
_ATT_ID = _k.AttemptId(_TASK_ID, 1)
_TOK = _k.FencingToken(11)
_REQ_ID = _k.RequestId("1" * 32)
_TX_ID = _k.TxId("2" * 32)
_NOW_UTC = "2026-06-01T00:00:00Z"


def _bk() -> _iso.BindingKey:
    return _iso.BindingKey(_RUNTIME_ID, _PROJ_ID, _REG_GEN)


def _valid_v3_payload(local_seq: int = 1) -> dict[str, Any]:
    return {
        "protocol_version": 3,
        "update_id": f"u-{local_seq}",
        "kind": "train",
        "phase": "train",
        "primary": {"current": local_seq, "total": 100, "unit": "step"},
        "metrics": {},
        "status_text": "",
    }


def _make_progress_envelope(
    progress_seq: int = 1_000_000_042,
) -> _iso.RequestEnvelope[_iso.PublishProgressRequestPayload]:
    payload = _valid_v3_payload()
    raw = _s.canonical_json_bytes(payload, record_type="publish_progress").decode("utf-8")
    digest = _k.Digest(_s.canonical_json_digest(payload))
    req = _iso.PublishProgressRequestPayload(
        task_id=_TASK_ID,
        attempt_id=_ATT_ID,
        fencing_token=_TOK,
        producer_context_id="inst-1:1",
        progress_seq=progress_seq,
        payload_json=raw,
        payload_digest=digest,
        observed_at=_NOW_UTC,
    )
    return _iso.RequestEnvelope(
        protocol_version=_iso.PROTOCOL_VERSION,
        runtime_id=_RUNTIME_ID,
        executor_epoch=_k.Epoch(1),
        request_id=_REQ_ID,
        tx_id=_TX_ID,
        operation_kind=_iso.OperationKind.PUBLISH_PROGRESS,
        binding_key=_bk(),
        canonical_shared_root="/tmp/shared",
        registry_revision=_k.Revision(1),
        delegator_principal=_k.PrincipalKind.LIVE_AGENT,
        binding_enabled=True,
        source_revisions={},
        deadline_mono=time.monotonic() + 5.0,
        payload=req,
    )


def _make_dummy_ctx(bk: _iso.BindingKey) -> Any:
    actor = _k.VerifiedActor.for_principal(
        _k.PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=_k.PrincipalKind.LIVE_AGENT,
        capabilities=_k.effective_capabilities(_k.PrincipalKind.WORKER, delegator=_k.PrincipalKind.LIVE_AGENT),
        runtime_id=_RUNTIME_ID,
        executor_epoch=_k.Epoch(1),
        registration_generation=_REG_GEN,
    )
    return SimpleNamespace(
        store=object(),
        actor=actor,
        registration_generation=_REG_GEN,
        binding_key=bk,
        mutation_fence=None,
    )


def _make_dummy_fence() -> Any:
    return SimpleNamespace(write_possible=False, is_epoch_still_current=lambda: True)


class _DummyPreg:
    def __init__(self) -> None:
        self.forgotten: list[_pm.AttemptKey] = []

    def is_halted_overflow(self, _key: _pm.AttemptKey) -> bool:
        return False

    def forget_attempt(self, key: _pm.AttemptKey) -> None:
        self.forgotten.append(key)

    def poll_batch(self, _live: Any, *, limit: int = 16) -> tuple[_pm.ProgressSample, ...]:
        del limit
        return ()


def _make_coord(bk: _iso.BindingKey, now: float = 100.0) -> tuple[_dp.DispatchCoordinator, _DummyPreg]:
    binding = _m.ProjectBinding(
        project_id=bk.project_id,
        shared_root="/tmp/shared",
        machine_name=_MACHINE,
        runtime_id=bk.runtime_id,
        binding_generation=bk.binding_gen,
        enabled=True,
        runtime_root="/tmp/r7-c4-rt",
    )
    st = _st.ReactorState(
        runtime_id=_RUNTIME_ID,
        instance_id=_INSTANCE_ID,
        startup_sequence=1,
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid=123,
        start_ticks=456,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        cold_census_complete=True,
    )
    st.bindings[bk] = _st.BindingRuntimeState(binding=binding, validated_registry_rev=_k.Revision(1))
    port = MagicMock()
    port.submit.return_value = None
    port.in_flight_bindings.return_value = frozenset()
    ledger = MagicMock(spec=_m.CapacityLedger)
    ledger.load_cpu_lane_policy.return_value = SimpleNamespace(capacity=4)
    lane = MagicMock(spec=_ll.LocalCommitLane)
    lane.ledger = ledger
    lane.evaluate_degraded_state.return_value = _st.DegradedAdmissionState()
    lane.submit.return_value = True
    preg = _DummyPreg()
    coord = _dp.DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        progress_reader=preg,
        machine_name=_MACHINE,
        runtime_root=Path("/tmp/r7-c4-rt"),
        available_gpus=(0, 1),
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=lambda: now,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    return coord, preg


# ---------------------------------------------------------------------------
# T2-P1-1: Terminal progress rejections return PROVEN_NO_EFFECT + superseded
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc_cls", "code"),
    [
        (_k.ConflictError, "attempt_not_eligible"),
        (_k.ConflictError, "attempt_not_live"),
        (_k.ConflictError, "task_cleaned"),
        (_k.ConflictError, "task_not_found"),
        (_k.AuthorityStaleError, "attempt_mismatch"),
        (_k.AuthorityStaleError, "fencing_token_mismatch"),
    ],
)
def test_handle_publish_progress_terminal_reject_does_not_retire_worker(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[_k.QexpError],
    code: str,
) -> None:
    def _reject(*_args: Any, **_kwargs: Any) -> Any:
        raise exc_cls(code, f"simulated {code}")

    monkeypatch.setattr(_proj, "publish_v3_snapshot", _reject)
    env = _make_progress_envelope(progress_seq=1_000_000_042)
    ctx = _make_dummy_ctx(env.binding_key)
    budget = _k.WorkBudget(_k.WorkBudgetPolicy(items_limit=4, operations_limit=16), clock_ns=time.monotonic_ns)
    fence = _make_dummy_fence()

    outcome = _iw.dispatch_handler_fenced(
        lambda e, _a, _f, b: _ew._handle_publish_progress(ctx, e, b),
        env,
        ctx.actor,
        fence,
        budget,
        mutating=False,
    )

    assert outcome.retiring is False
    assert outcome.authority_status is _k.AuthorityStatus.CURRENT
    assert outcome.effect_status is _k.EffectStatus.PROVEN_NO_EFFECT
    assert isinstance(outcome.payload, _iso.PublishProgressResponsePayload)
    assert outcome.payload.superseded is True
    assert outcome.payload.accepted_progress_seq == env.payload.progress_seq


def test_handle_publish_progress_reg_auth_keeps_zero_seq_and_reraises_unhandled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _make_progress_envelope(progress_seq=1_000_000_009)
    ctx = _make_dummy_ctx(env.binding_key)
    budget = _k.WorkBudget(_k.WorkBudgetPolicy(items_limit=4, operations_limit=16), clock_ns=time.monotonic_ns)

    def _reg_err(*_args: Any, **_kwargs: Any) -> Any:
        raise _k.AuthorityStaleError("registration_superseded", "stale reg")

    monkeypatch.setattr(_proj, "publish_v3_snapshot", _reg_err)
    res = _ew._handle_publish_progress(ctx, env, budget)
    assert res.effect_status is _k.EffectStatus.PROVEN_NO_EFFECT
    assert res.payload is not None
    assert res.payload.superseded is True
    assert res.payload.accepted_progress_seq == 0

    def _corrupt(*_args: Any, **_kwargs: Any) -> Any:
        raise _k.FailClosedError("existing_progress_unreadable", "corrupt snapshot")

    monkeypatch.setattr(_proj, "publish_v3_snapshot", _corrupt)
    with pytest.raises(_k.FailClosedError, match="corrupt snapshot"):
        _ew._handle_publish_progress(ctx, env, budget)


def test_on_progress_drops_terminal_rejection_and_allows_eviction() -> None:
    bk = _bk()
    now = 100.0
    coord, preg = _make_coord(bk, now=now)
    pk = (_PROJ_ID, _ATT_ID)
    sample = _pm.ProgressSample(_PROJ_ID, _TASK_ID, _ATT_ID, _TOK, 1_000_000_042, _valid_v3_payload(), 42, _NOW_UTC)
    coord._seen_progress_attempts.add(pk)

    req = coord._mk_req(bk, _iso.OperationKind.PUBLISH_PROGRESS, None)
    coord._inflight[req.request_id] = _dp._PortMeta(req, prog_key=pk, prog_sample=sample)
    ev = _iso.PortEvent(
        request_id=req.request_id,
        tx_id=req.tx_id,
        operation_kind=_iso.OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=_k.ReasonRef("project", "invariant_violation"),
        worker_slot=0,
        latency_ms=1.0,
        payload=_iso.PublishProgressResponsePayload(
            task_id=_TASK_ID,
            attempt_id=_ATT_ID,
            accepted_progress_seq=sample.progress_seq,
            superseded=True,
        ),
    )
    coord.ingest_port_event(ev, now_mono=now)
    assert pk not in coord._prog_buf
    assert pk not in coord._prog_retry_after

    coord._evict_retired_mailbox_attempts(live=())
    assert pk not in coord._seen_progress_attempts
    assert pk not in coord._pending_evict_attempts
    assert preg.forgotten == [pk]


def test_on_progress_drops_superseded_zero_seq_only_when_pending_evict() -> None:
    bk = _bk()
    now = 100.0
    coord, preg = _make_coord(bk, now=now)
    pk = (_PROJ_ID, _ATT_ID)
    sample = _pm.ProgressSample(_PROJ_ID, _TASK_ID, _ATT_ID, _TOK, 1_000_000_010, _valid_v3_payload(), 10, _NOW_UTC)
    zero_payload = _iso.PublishProgressResponsePayload(
        task_id=_TASK_ID,
        attempt_id=_ATT_ID,
        accepted_progress_seq=0,
        superseded=True,
    )

    # Not pending eviction -> keep retrying.
    req1 = coord._mk_req(bk, _iso.OperationKind.PUBLISH_PROGRESS, None)
    coord._inflight[req1.request_id] = _dp._PortMeta(req1, prog_key=pk, prog_sample=sample)
    ev1 = _iso.PortEvent(
        request_id=req1.request_id,
        tx_id=req1.tx_id,
        operation_kind=_iso.OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=_k.ReasonRef("project", "invariant_violation"),
        worker_slot=0,
        latency_ms=1.0,
        payload=zero_payload,
    )
    coord.ingest_port_event(ev1, now_mono=now)
    assert coord._prog_buf[pk] == sample
    assert pk in coord._prog_retry_after

    # Pending eviction -> drop immediately and evict.
    coord._prog_buf.pop(pk, None)
    coord._pending_evict_attempts.add(pk)
    req2 = coord._mk_req(bk, _iso.OperationKind.PUBLISH_PROGRESS, None)
    coord._inflight[req2.request_id] = _dp._PortMeta(req2, prog_key=pk, prog_sample=sample)
    ev2 = _iso.PortEvent(
        request_id=req2.request_id,
        tx_id=req2.tx_id,
        operation_kind=_iso.OperationKind.PUBLISH_PROGRESS,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=_k.ReasonRef("project", "invariant_violation"),
        worker_slot=0,
        latency_ms=1.0,
        payload=zero_payload,
    )
    coord.ingest_port_event(ev2, now_mono=now)
    assert pk not in coord._prog_buf
    assert pk not in coord._prog_retry_after
    coord._evict_retired_mailbox_attempts(live=())
    assert pk not in coord._pending_evict_attempts
    assert preg.forgotten == [pk]


# ---------------------------------------------------------------------------
# T2-P1-2: AgentReactor._budget() passes soft_deadline_ms by keyword
# ---------------------------------------------------------------------------


def test_reactor_budget_sets_soft_deadline_ms_not_bytes_limit() -> None:
    reactor = object.__new__(_rx.AgentReactor)
    reactor._phase_budget_ms = 250

    budget = reactor._budget(items=12, ops=48)
    policy = budget.policy

    assert policy.items_limit == 12
    assert policy.operations_limit == 48
    assert policy.soft_deadline_ms == 250
    assert policy.bytes_limit == _k.WorkBudgetPolicy().bytes_limit
