"""Focused unit regression tests for Round-3 Audit Track C2 (R3-1, R3-2, R3-4, R3-7)."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import project as _p
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.entry import worker as _worker
from qqtools.plugins.qexp.isolation.codec import SchemaCodec
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.runner import ObligationRunner, ProgressScope, RunnerContext, WaitScope
from qqtools.qexp import progress as _progress

_DIGEST = _k.Digest("a" * 64)
_NOW = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)


def _worker_actor() -> _k.VerifiedActor:
    return _k.VerifiedActor(
        principal=_k.PrincipalKind.WORKER,
        delegator=_k.PrincipalKind.LIVE_AGENT,
        machine_name=_k.MachineName("m1"),
        capabilities=_k.PrincipalCapabilities.ADVANCE_OBLIGATION | _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
    )


def _budget(*, ops: int = 256, bytes_limit: int = 4 * 1024 * 1024) -> _k.WorkBudget:
    return _k.WorkBudget(
        _k.WorkBudgetPolicy(
            items_limit=ops,
            operations_limit=ops,
            bytes_limit=bytes_limit,
            soft_deadline_ms=10_000,
        ),
        clock_ns=time.monotonic_ns,
    )


# ---------------------------------------------------------------------------
# R3-1: Interrupted outbox retirement & pending-sync observation invalidation
# ---------------------------------------------------------------------------


def test_r3_1_read_outbox_revision_returns_none_when_pending_sync_exists(tmp_path: Path) -> None:
    outbox_dir = tmp_path / "outbox"
    outbox_dir.mkdir()
    ctx = SimpleNamespace(
        store=SimpleNamespace(
            layout=SimpleNamespace(obligation_outbox_dir=outbox_dir),
            reader=SimpleNamespace(read_obligation_outbox=lambda **_kw: SimpleNamespace(rev=_k.Revision(42))),
        )
    )
    assert _worker._read_outbox_revision_bounded(ctx) == 42

    (outbox_dir / _p.OBLIGATION_PENDING_SYNC_FILENAME).write_text("{}", encoding="utf-8")
    assert _worker._read_outbox_revision_bounded(ctx) is None


def _make_store(tmp_path: Path) -> _p.ProjectStore:
    store = _p.ProjectStore(tmp_path, storage=_s.DurableStore())
    store.layout.locks_dir.mkdir(parents=True, exist_ok=True)
    store.layout.obligation_outbox_dir.mkdir(parents=True, exist_ok=True)
    schema_lock = Path(store.locks.schema_key().canonical_path)
    schema_lock.parent.mkdir(parents=True, exist_ok=True)
    schema_lock.touch(exist_ok=True)
    return store


def test_r3_1_runner_reconciles_pending_sync_on_empty_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(tmp_path)
    outbox_dir = store.layout.obligation_outbox_dir
    outbox_dir.mkdir(parents=True, exist_ok=True)
    pending_file = outbox_dir / _p.OBLIGATION_PENDING_SYNC_FILENAME
    pending_file.write_text("{}", encoding="utf-8")

    reconcile_calls: list[dict[str, Any]] = []
    probe_count = 0

    def _fake_reconcile(
        *,
        actor: _k.VerifiedActor,
        fence: _p.MutationFence | None = None,
        budget: _k.WorkBudget | None = None,
    ) -> bool:
        reconcile_calls.append({"actor": actor, "fence": fence, "budget": budget})
        pending_file.unlink()
        return True

    def _confirm_outbox_tail(**_kw: object) -> _p.OutboxTailProof:
        nonlocal probe_count
        probe_count += 1
        if pending_file.exists():
            return _p.OutboxTailProof(True, True, False, _k.Revision(7), 0, 0)
        return _p.OutboxTailProof(False, False, True, _k.Revision(8), 0, 0)

    monkeypatch.setattr(store, "reconcile_pending_sync", _fake_reconcile)
    monkeypatch.setattr(
        store,
        "select_due_obligation",
        lambda **_kw: SimpleNamespace(
            status="empty",
            budget_exhausted=False,
            continuation=None,
            outbox_rev=_k.Revision(7),
        ),
    )
    monkeypatch.setattr(store, "confirm_outbox_tail", _confirm_outbox_tail)
    ctx = RunnerContext(
        project_id=_k.ProjectId("proj-r3-1"),
        layout=store.layout,
        store=store,
        reader=store.reader,
        local_machine_name=_k.MachineName("m1"),
        now_utc=lambda: _NOW,
    )
    report = ObligationRunner().advance_step(ctx, _budget(), actor=_worker_actor())
    assert len(reconcile_calls) == 1
    assert reconcile_calls[0]["budget"] is not None
    assert probe_count == 2
    assert not pending_file.exists()
    assert report.progress_scope is ProgressScope.OUTBOX_DRAINED
    assert report.shared_write_committed is True
    assert report.shared_write_effect is _k.EffectStatus.COMMITTED
    assert report.tail_proof.confirmed_global_empty is True


def test_r3_1_runner_reports_unknown_when_pending_sync_reconcile_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(tmp_path)
    outbox_dir = store.layout.obligation_outbox_dir
    outbox_dir.mkdir(parents=True, exist_ok=True)
    pending_file = outbox_dir / _p.OBLIGATION_PENDING_SYNC_FILENAME
    pending_file.write_text("{}", encoding="utf-8")

    called = False

    def _failing_reconcile(**_kw: object) -> bool:
        nonlocal called
        called = True
        raise OSError("simulated transient write failure")

    monkeypatch.setattr(store, "reconcile_pending_sync", _failing_reconcile)
    monkeypatch.setattr(
        store,
        "select_due_obligation",
        lambda **_kw: SimpleNamespace(
            status="empty",
            budget_exhausted=False,
            continuation=None,
            outbox_rev=_k.Revision(7),
        ),
    )
    monkeypatch.setattr(
        store,
        "confirm_outbox_tail",
        lambda **_kw: _p.OutboxTailProof(True, True, False, _k.Revision(7), 0, 0),
    )
    ctx = RunnerContext(
        project_id=_k.ProjectId("proj-r3-1"),
        layout=store.layout,
        store=store,
        reader=store.reader,
        local_machine_name=_k.MachineName("m1"),
        now_utc=lambda: _NOW,
    )
    report = ObligationRunner().advance_step(ctx, _budget(), actor=_worker_actor())
    assert called is True
    assert report.wait_scope is WaitScope.RETRY_BACKOFF
    assert report.shared_write_committed is False
    assert report.shared_write_effect is _k.EffectStatus.UNKNOWN
    assert report.tail_proof.idle_blocking is True


def test_r3_1_runner_maps_budget_exhausted_error_from_reconcile_pending_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _make_store(tmp_path)
    pending_file = store.layout.obligation_outbox_dir / _p.OBLIGATION_PENDING_SYNC_FILENAME
    pending_file.write_text("{}", encoding="utf-8")

    def _exhaust_reconcile(**_kw: object) -> bool:
        raise _k.BudgetExhaustedError("budget_exhausted", "simulated budget limit")

    monkeypatch.setattr(store, "reconcile_pending_sync", _exhaust_reconcile)
    monkeypatch.setattr(
        store,
        "select_due_obligation",
        lambda **_kw: SimpleNamespace(
            status="empty",
            budget_exhausted=False,
            continuation=None,
            outbox_rev=_k.Revision(7),
        ),
    )
    monkeypatch.setattr(
        store,
        "confirm_outbox_tail",
        lambda **_kw: _p.OutboxTailProof(True, True, False, _k.Revision(7), 0, 0),
    )
    ctx = RunnerContext(
        project_id=_k.ProjectId("proj-r3-1"),
        layout=store.layout,
        store=store,
        reader=store.reader,
        local_machine_name=_k.MachineName("m1"),
        now_utc=lambda: _NOW,
    )
    report = ObligationRunner().advance_step(ctx, _budget(), actor=_worker_actor())
    assert report.wait_scope is WaitScope.BUDGET_EXHAUSTED
    assert report.shared_write_committed is False
    assert report.shared_write_effect is _k.EffectStatus.PROVEN_NO_EFFECT
    assert report.tail_proof.idle_blocking is True


# ---------------------------------------------------------------------------
# R3-2: Interrupted ARMING / infeasible ACTIVE Gather recovery discovery
# ---------------------------------------------------------------------------


def test_r3_2_observe_scope_codec_round_trips_gather_maintenance_task_id() -> None:
    codec = SchemaCodec()
    tid = _k.TaskId("gather000001")
    with_id = _iso.ObserveScopeStateResponsePayload(
        scope_kind="quiescence",
        verdict=_k.ProofVerdict.VERIFIED,
        gather_maintenance_task_id=tid,
    )
    raw = codec.encode_bytes(_iso.ObserveScopeStateResponsePayload, with_id, max_bytes=65536)
    decoded = codec.decode_bytes(_iso.ObserveScopeStateResponsePayload, raw, max_bytes=65536)
    assert decoded.gather_maintenance_task_id == tid

    without_id = _iso.ObserveScopeStateResponsePayload(
        scope_kind="quiescence",
        verdict=_k.ProofVerdict.VERIFIED,
    )
    raw_none = codec.encode_bytes(_iso.ObserveScopeStateResponsePayload, without_id, max_bytes=65536)
    assert b"gather_maintenance_task_id" not in raw_none
    assert (
        codec.decode_bytes(_iso.ObserveScopeStateResponsePayload, raw_none, max_bytes=65536).gather_maintenance_task_id
        is None
    )


@pytest.mark.parametrize("scope_kind", ["primary_demand", "quiescence"])
def test_r3_2_observe_scope_discovers_arming_gather_slot_even_without_machine_view(
    monkeypatch: pytest.MonkeyPatch,
    scope_kind: str,
) -> None:
    tid = _k.TaskId("abcd23456789")
    slot = SimpleNamespace(
        phase="ARMING",
        arming_new_target=SimpleNamespace(task_id=tid),
        active_target=None,
    )
    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: None)
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("m1"),
        store=SimpleNamespace(
            reader=SimpleNamespace(
                read_gather_slot=lambda _m, **_kw: slot,
                read_obligation_outbox=lambda **_kw: SimpleNamespace(rev=_k.Revision(3)),
            ),
        ),
    )
    req_env = SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(scope_kind=scope_kind, scope_keys=("gpu",))  # type: ignore[arg-type]
    )
    res = _worker._handle_observe_scope(ctx, req_env, _budget())
    assert res.payload.gather_maintenance_task_id == tid


@pytest.mark.parametrize("scope_kind", ["primary_demand", "quiescence"])
def test_r3_2_observe_scope_discovers_infeasible_active_gather_slot(
    monkeypatch: pytest.MonkeyPatch,
    scope_kind: str,
) -> None:
    tid = _k.TaskId("efgh23456789")
    slot = SimpleNamespace(
        phase="ACTIVE",
        arming_new_target=None,
        active_target=SimpleNamespace(task_id=tid),
    )
    fake_view = SimpleNamespace(
        unreserved_gpu_capacity=0,
        unreserved_cpu_capacity=0,
        group_gpu_usage={},
    )
    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: fake_view)
    monkeypatch.setattr(
        _worker,
        "_make_queue_engine",
        lambda _ctx: SimpleNamespace(
            probe_primary_demand=lambda *_a, **_kw: SimpleNamespace(
                state=_k.PrimaryDemandState.NO_PRIMARY_DEMAND,
                reason=None,
                coverage_proof=SimpleNamespace(proof_digest=_DIGEST),
                witness=None,
            ),
            probe_quiescence=lambda *_a, **_kw: SimpleNamespace(
                coverage=None,
                reason=None,
                coverage_proof=SimpleNamespace(proof_digest=_DIGEST),
                has_primary_demand=False,
                quiescent=True,
            ),
        ),
    )
    monkeypatch.setattr(
        _worker._ready_inspect,
        "eval_gather_slot",
        lambda *_a, **_kw: SimpleNamespace(state=_k.GatherPolicyState.PERMANENTLY_INFEASIBLE),
    )
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("m1"),
        store=SimpleNamespace(
            reader=SimpleNamespace(
                read_gather_slot=lambda _m, **_kw: slot,
                read_obligation_outbox=lambda **_kw: SimpleNamespace(rev=_k.Revision(9)),
            ),
        ),
    )
    req_env = SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(scope_kind=scope_kind, scope_keys=("gpu",))  # type: ignore[arg-type]
    )
    res = _worker._handle_observe_scope(ctx, req_env, _budget())
    assert res.payload.gather_maintenance_task_id == tid


def test_r3_2_observe_scope_fence_discovers_offline_peer_arming_gather_slot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tid = _k.TaskId("abcd23456789")
    gathers_dir = tmp_path / "scheduling" / "gathers"
    (gathers_dir / "peer-offline").mkdir(parents=True)
    idle_slot = SimpleNamespace(phase="IDLE", arming_new_target=None, active_target=None)
    peer_slot = SimpleNamespace(phase="ARMING", arming_new_target=SimpleNamespace(task_id=tid), active_target=None)

    def _read_gather(machine: _k.MachineName, **_kw: object):
        return peer_slot if machine.value == "peer-offline" else idle_slot

    fake_verifier = SimpleNamespace(
        capture_vector=lambda *_a, **_kw: (
            _worker._pj.CoverageStatus.VERIFIED,
            SimpleNamespace(all_entries=lambda: ()),
            (),
        ),
        finalize_proof=lambda _v: SimpleNamespace(
            verdict=_k.ProofVerdict.VERIFIED,
            proof=SimpleNamespace(proof_digest=_DIGEST),
            envelope=SimpleNamespace(reason=None),
        ),
    )
    monkeypatch.setattr(_worker._pj, "CoverageVerifier", lambda *_a, **_kw: fake_verifier)
    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: None)
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("m1"),
        binding_key=SimpleNamespace(project_id=_k.ProjectId("proj-r3-2")),
        durable=_s.DurableStore(),
        store=SimpleNamespace(
            layout=SimpleNamespace(gathers_dir=gathers_dir, obligation_outbox_dir=tmp_path / "outbox"),
            locks=SimpleNamespace(hierarchy=None),
            reader=SimpleNamespace(
                read_gather_slot=_read_gather,
                read_obligation_outbox=lambda **_kw: SimpleNamespace(rev=_k.Revision(5)),
            ),
        ),
    )
    req_env = SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(scope_kind="scope_fence", scope_keys=("ready:catalog",))
    )
    res = _worker._handle_observe_scope(ctx, req_env, _budget())
    assert res.payload.gather_maintenance_task_id == tid


def test_r3_2_peer_gather_scan_rotates_fairly_beyond_64_peers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gathers_dir = tmp_path / "scheduling" / "gathers"
    for i in range(128):
        (gathers_dir / f"peer-{i:03d}").mkdir(parents=True)
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("local-m1"),
        binding_key=SimpleNamespace(project_id=_k.ProjectId("proj-r3-2-rot")),
        store=SimpleNamespace(layout=SimpleNamespace(gathers_dir=gathers_dir)),
    )
    _worker._close_peer_gather_scan_iters()
    raw_steps_per_turn: list[int] = []
    real_scandir = _worker.os.scandir

    class _CountingIter:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self._turn_steps = 0

        def __next__(self) -> Any:
            self._turn_steps += 1
            return next(self._inner)

        def close(self) -> None:
            self._inner.close()

    holder: list[_CountingIter] = []

    def _counting_scandir(path: Path) -> _CountingIter:
        it = _CountingIter(real_scandir(path))
        holder.append(it)
        return it

    monkeypatch.setattr(_worker.os, "scandir", _counting_scandir)
    try:
        seen: set[str] = set()
        for _ in range(9):
            before = holder[-1]._turn_steps if holder else 0
            batch = tuple(_worker._iter_peer_gather_machines_bounded(ctx))
            if holder:
                after = holder[-1]._turn_steps
                raw_steps_per_turn.append(after - before if after >= before else after)
            seen.update(m.value for m in batch)
        assert max(raw_steps_per_turn) <= _worker._GATHER_PEER_SCAN_LIMIT
        assert "peer-000" in seen
        assert "peer-127" in seen
        assert len(seen) == 128
        rec_batch = tuple(_worker._iter_peer_gather_machines_bounded(ctx, purpose="reconcile"))
        assert len(rec_batch) == _worker._GATHER_PEER_SCAN_LIMIT
    finally:
        _worker._close_peer_gather_scan_iters()


def test_r3_2_peer_gather_discovery_no_intrabatch_starvation(tmp_path: Path) -> None:
    gathers_dir = tmp_path / "scheduling" / "gathers"
    (gathers_dir / "peer-a").mkdir(parents=True)
    (gathers_dir / "peer-b").mkdir(parents=True)
    tid_a, tid_b = _k.TaskId("abcd23456789"), _k.TaskId("efgh23456789")
    idle_slot = SimpleNamespace(
        phase="IDLE", generation=1, active_target=None, arming_new_target=None, arming_old_target=None
    )
    slots = {
        "peer-a": SimpleNamespace(
            phase="ARMING",
            generation=2,
            active_target=None,
            arming_new_target=SimpleNamespace(task_id=tid_a),
            arming_old_target=None,
        ),
        "peer-b": SimpleNamespace(
            phase="ARMING",
            generation=2,
            active_target=None,
            arming_new_target=SimpleNamespace(task_id=tid_b),
            arming_old_target=None,
        ),
    }
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("local-m1"),
        binding_key=SimpleNamespace(project_id=_k.ProjectId("proj-r3-2-lazy")),
        store=SimpleNamespace(
            layout=SimpleNamespace(gathers_dir=gathers_dir),
            reader=SimpleNamespace(read_gather_slot=lambda m, **_kw: slots.get(m.value, idle_slot)),
        ),
    )
    _worker._close_peer_gather_scan_iters()
    try:
        hit1 = _worker._discover_gather_maintenance_task_id(ctx, None)
        hit2 = _worker._discover_gather_maintenance_task_id(ctx, None)
        assert {hit1, hit2} == {tid_a, tid_b}
    finally:
        _worker._close_peer_gather_scan_iters()


@pytest.mark.parametrize(
    ("phase", "peer_status", "expected_action", "expected_infeasible"),
    [
        ("ACTIVE", "retired", "released_to_idle", True),
        ("ARMING", "active", "rolled_back_to_idle", False),
    ],
)
def test_r3_2_maybe_reconcile_gather_maintenance_targets_peer_slot(
    tmp_path: Path,
    phase: str,
    peer_status: str,
    expected_action: str,
    expected_infeasible: bool,
) -> None:
    import inspect

    real_sig = inspect.signature(_p.ProjectStore.reconcile_gather_slot)
    tid = _k.TaskId("abcd23456789")
    peer_machine = _k.MachineName("peer-target")
    idle_slot = SimpleNamespace(
        phase="IDLE", generation=1, active_target=None, arming_new_target=None, arming_old_target=None
    )
    peer_slot = SimpleNamespace(
        phase=phase,
        generation=3,
        active_target=SimpleNamespace(task_id=tid) if phase == "ACTIVE" else None,
        arming_new_target=SimpleNamespace(task_id=tid) if phase == "ARMING" else None,
        arming_old_target=None,
    )
    reconcile_calls: list[dict[str, Any]] = []
    gathers_dir = tmp_path / "scheduling" / "gathers"
    (gathers_dir / peer_machine.value).mkdir(parents=True)

    def _typed_reconcile(
        machine_name: _k.MachineName,
        *,
        now_utc: datetime,
        expected_gather_generation: _k.Generation | None = None,
        actor: _k.VerifiedActor,
        fence: Any = None,
        machine_view: _k.MachineView | None = None,
        target_structurally_infeasible: bool = False,
    ) -> SimpleNamespace:
        # Validate exact signature compatibility against ProjectStore.reconcile_gather_slot.
        real_sig.bind(
            None,
            machine_name,
            now_utc=now_utc,
            expected_gather_generation=expected_gather_generation,
            actor=actor,
            fence=fence,
            machine_view=machine_view,
            target_structurally_infeasible=target_structurally_infeasible,
        )
        reconcile_calls.append(
            {
                "machine": machine_name,
                "expected_gather_generation": expected_gather_generation,
                "target_structurally_infeasible": target_structurally_infeasible,
            }
        )
        return SimpleNamespace(action=expected_action)

    ctx = SimpleNamespace(
        machine_name=_k.MachineName("local-m1"),
        binding_key=SimpleNamespace(project_id=_k.ProjectId("proj-r3-2-peer")),
        actor=_worker_actor(),
        mutation_fence=None,
        registration_generation=_k.Generation(1),
        store=SimpleNamespace(
            layout=SimpleNamespace(gathers_dir=gathers_dir),
            reader=SimpleNamespace(
                read_gather_slot=lambda m, **_kw: peer_slot if m == peer_machine else idle_slot,
                read_task=lambda _t, **_kw: SimpleNamespace(
                    scheduling=SimpleNamespace(gather=SimpleNamespace(target_machine=peer_machine))
                ),
                read_machine_state=lambda *_a, **_kw: None,
                read_machine_registration=lambda m, **_kw: SimpleNamespace(
                    status=peer_status if m == peer_machine else "active",
                    registration_generation=_k.Generation(2),
                ),
            ),
            reconcile_gather_slot=_typed_reconcile,
        ),
    )
    reason, exhausted = _worker._maybe_reconcile_gather_maintenance(ctx, _budget(), target_task_id=tid.value)
    assert exhausted is False
    assert reason is not None
    assert reason.code == f"gather_recovery_{expected_action}"
    assert len(reconcile_calls) == 1
    assert reconcile_calls[0]["machine"] == peer_machine
    assert reconcile_calls[0]["expected_gather_generation"] == _k.Generation(3)
    assert reconcile_calls[0]["target_structurally_infeasible"] is expected_infeasible


# ---------------------------------------------------------------------------
# R3-4: 4,096-page Ready CoW candidate finalization stays within 64 KiB
# ---------------------------------------------------------------------------


def _build_and_finalize_pages(
    tmp_path: Path,
    *,
    num_pages: int,
    checkpoint_refs: int,
    candidate_gen: str,
) -> tuple[_cow.CowPageStore, _cow.CowCandidateState]:
    store = _cow.CowPageStore(
        tmp_path / candidate_gen,
        project_id=_k.ProjectId("proj-r3-4"),
        domain="ready",
        scope_key=_k.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation="inc-r3-4",
        target_rev=1,
        source_evidence_digest=_DIGEST,
        source_scope_rev=1,
        candidate_gen=candidate_gen,
    )
    for i in range(num_pages):
        key = (f"sub{i:04d}.cpu.w{i % 64}", i, f"t-{i:04d}")
        step = builder.append_page(
            state,
            entries=({"queue_rank": i, "task_id": f"t-{i:04d}"},),
            min_key=key,
            max_key=key,
        )
        assert step.committed is True
        state = step.state

    fin = builder.finalize_manifest(state, checkpoint_refs=checkpoint_refs)
    assert fin.committed is True
    assert fin.state.is_finalized
    return store, fin.state


def test_r3_4_default_packing_finalizes_4096_pages_within_manifest_limit(tmp_path: Path) -> None:
    store, final_state = _build_and_finalize_pages(
        tmp_path,
        num_pages=4096,
        checkpoint_refs=_cow.COW_CANDIDATE_CHECKPOINT_REFS,
        candidate_gen="cand-4096-default",
    )
    assert final_state.manifest_path is not None
    manifest_bytes = (store._base_dir / final_state.manifest_path).read_bytes()
    assert len(manifest_bytes) <= _cow.COW_MANIFEST_MAX_BYTES
    manifest = store.read_manifest(final_state.manifest_path, expected_digest=final_state.manifest_digest)
    assert len(manifest["page_dir_refs"]) <= 64
    all_refs = store.iter_manifest_page_refs(manifest)
    assert len(all_refs) == 4096


def test_r3_4_multiturn_bounded_4096_pages_within_manifest_limit(tmp_path: Path) -> None:
    store = _cow.CowPageStore(
        tmp_path / "cand-4096-multiturn",
        project_id=_k.ProjectId("proj-r3-4"),
        domain="ready",
        scope_key=_k.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation="inc-r3-4",
        target_rev=1,
        source_evidence_digest=_DIGEST,
        source_scope_rev=1,
        candidate_gen="cand-4096-multiturn",
    )
    for i in range(4096):
        key = (f"sub{i:04d}.cpu.w{i % 64}", i, f"t-{i:04d}")
        step = builder.append_page(
            state,
            entries=({"queue_rank": i, "task_id": f"t-{i:04d}"},),
            min_key=key,
            max_key=key,
        )
        assert step.committed is True
        state = step.state

    turns = 0
    while not state.is_finalized:
        turns += 1
        fin = builder.finalize_manifest(
            state,
            budget=_budget(ops=160, bytes_limit=2 * 1024 * 1024),
        )
        state = fin.state
        assert turns <= 64
    assert state.manifest_path is not None
    manifest_bytes = (store._base_dir / state.manifest_path).read_bytes()
    assert len(manifest_bytes) <= _cow.COW_MANIFEST_MAX_BYTES
    manifest = store.read_manifest(state.manifest_path, expected_digest=state.manifest_digest)
    assert len(manifest["page_dir_refs"]) <= 64
    all_refs = store.iter_manifest_page_refs(manifest)
    assert len(all_refs) == 4096
    assert all_refs[0].min_key[0] == "sub0000.cpu.w0"
    assert all_refs[-1].max_key[0] == "sub4095.cpu.w63"


def test_r3_4_min_16_op_budget_4096_pages_extends_tail_dir_within_manifest_limit(tmp_path: Path) -> None:
    store = _cow.CowPageStore(
        tmp_path / "cand-4096-16op",
        project_id=_k.ProjectId("proj-r3-4"),
        domain="ready",
        scope_key=_k.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation="inc-r3-4",
        target_rev=1,
        source_evidence_digest=_DIGEST,
        source_scope_rev=1,
        candidate_gen="cand-4096-16op",
    )
    for i in range(4096):
        key = (f"sub{i:04d}.cpu.w{i % 64}", i, f"t-{i:04d}")
        step = builder.append_page(
            state,
            entries=({"queue_rank": i, "task_id": f"t-{i:04d}"},),
            min_key=key,
            max_key=key,
        )
        assert step.committed is True
        state = step.state

    turns = 0
    while not state.is_finalized:
        turns += 1
        fin = builder.finalize_manifest(
            state,
            budget=_budget(ops=16, bytes_limit=2 * 1024 * 1024),
            checkpoint_refs=11,
        )
        state = fin.state
        assert turns <= 1024
    assert state.manifest_path is not None
    manifest_bytes = (store._base_dir / state.manifest_path).read_bytes()
    assert len(manifest_bytes) <= _cow.COW_MANIFEST_MAX_BYTES
    manifest = store.read_manifest(state.manifest_path, expected_digest=state.manifest_digest)
    assert len(manifest["page_dir_refs"]) <= 40
    all_refs = store.iter_manifest_page_refs(manifest)
    assert len(all_refs) == 4096
    assert all_refs[0].min_key[0] == "sub0000.cpu.w0"
    assert all_refs[-1].max_key[0] == "sub4095.cpu.w63"


def test_r3_4_tail_extension_rejects_corrupted_earlier_dir_ref(tmp_path: Path) -> None:
    store = _cow.CowPageStore(
        tmp_path / "cand-tamper-tail",
        project_id=_k.ProjectId("proj-r3-4"),
        domain="ready",
        scope_key=_k.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation="inc-r3-4",
        target_rev=1,
        source_evidence_digest=_DIGEST,
        source_scope_rev=1,
        candidate_gen="cand-tamper-tail",
    )
    for i in range(6):
        key = (f"sub{i:04d}.cpu.w0", i, f"t-{i:04d}")
        step = builder.append_page(
            state,
            entries=({"queue_rank": i, "task_id": f"t-{i:04d}"},),
            min_key=key,
            max_key=key,
        )
        assert step.committed is True
        state = step.state

    # Checkpoint first 2 pages into dir 0.
    first = builder._checkpoint_next_dir_node(state, chunk_size=2, budget=None, max_bytes=_cow.COW_MANIFEST_MAX_BYTES)
    state = first.state
    assert state.dirs_written == 1
    assert state.pages_checkpointed == 2

    # Corrupt dir_refs[0].entry_count without updating dir_refs_chain_digest.
    import json

    idx_path = store._base_dir / _cow.candidate_dir_index_rel("cand-tamper-tail", 1)
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    if isinstance(idx_data["dir_refs"][0], list):
        idx_data["dir_refs"][0][3] = 999
    else:
        idx_data["dir_refs"][0]["entry_count"] = 999
    idx_path.write_text(json.dumps(idx_data, sort_keys=True, separators=(",", ":")), encoding="utf-8")

    with pytest.raises(_cow.ProjectionUnavailableError, match="dir_refs payload does not match"):
        builder._checkpoint_next_dir_node(state, chunk_size=2, budget=None, max_bytes=_cow.COW_MANIFEST_MAX_BYTES)


def test_r3_4_min_16_op_crash_replay_advances_without_stalling(tmp_path: Path) -> None:
    store = _cow.CowPageStore(
        tmp_path / "cand-16op-replay",
        project_id=_k.ProjectId("proj-r3-4"),
        domain="ready",
        scope_key=_k.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation="inc-r3-4",
        target_rev=1,
        source_evidence_digest=_DIGEST,
        source_scope_rev=1,
        candidate_gen="cand-16op-replay",
    )
    for i in range(18):
        key = (f"sub{i:04d}.cpu.w0", i, f"t-{i:04d}")
        step = builder.append_page(
            state,
            entries=({"queue_rank": i, "task_id": f"t-{i:04d}"},),
            min_key=key,
            max_key=key,
        )
        assert step.committed is True
        state = step.state

    # Turn 1: checkpoint first 9 pages into dir 0.
    t1 = builder._checkpoint_next_dir_node(
        state, chunk_size=9, budget=_budget(ops=16, bytes_limit=2 * 1024 * 1024), max_bytes=_cow.COW_MANIFEST_MAX_BYTES
    )
    assert t1.state.pages_checkpointed == 9

    # Simulate crash after writing the extended dir_node for pages [0..18) but before writing dir_index.
    refs_18 = []
    for i in range(18):
        rel = _cow.candidate_page_rel("cand-16op-replay", i, 1)
        env = store.read_page(rel)
        refs_18.append(
            _cow.CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
        )
    ext_rel = _cow._candidate_dir_node_ext_rel("cand-16op-replay", 0, 18, 1)
    store.write_dir_node(
        incarnation="inc-r3-4",
        dir_rev=1,
        dir_index=0,
        page_refs=refs_18,
        rel_path=ext_rel,
    )

    # Turn 2: replay with minimum 16-op budget & checkpoint_refs=9 must verify and advance cleanly to 18.
    t2 = builder.finalize_manifest(t1.state, budget=_budget(ops=16, bytes_limit=2 * 1024 * 1024), checkpoint_refs=9)
    assert t2.state.pages_checkpointed == 18
    assert t2.state.dirs_written == 1


# ---------------------------------------------------------------------------
# R3-7: SDK fast-slot lost-wakeup race
# ---------------------------------------------------------------------------


def test_r3_7_fast_slot_deadline_crossing_wakes_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[int] = []
    first_done = threading.Event()
    second_done = threading.Event()

    def _fake_replace(_path: Path, payload: dict[str, Any], *, max_bytes: int) -> None:
        del max_bytes
        val = int(payload["activity"]["current"])
        written.append(val)
        if val == 1:
            first_done.set()
        elif val == 2:
            second_done.set()

    monkeypatch.setattr(_progress, "replace_advisory_snapshot", _fake_replace)
    rep = _progress._Reporter(tmp_path / "progress.json", interval_seconds=0.05, detail=True)
    try:
        assert rep.offer(
            stage="train", current=1, total=10, unit="step", message=None, metrics={"x": 1.0}, overall=None
        )
        assert first_done.wait(timeout=2.0)

        # Duck-typed scalar whose .item() intentionally crosses _next_due.
        class _SlowScalar:
            def item(self) -> float:
                time.sleep(0.12)
                return 2.0

        ok = rep.offer(
            stage="train",
            current=2,
            total=10,
            unit="step",
            message=None,
            metrics={"x": _SlowScalar()},
            overall=None,
        )
        assert ok is True
        assert second_done.wait(timeout=2.0), f"Lost wakeup: written={written}, fast_slot={rep._fast_slot is not None}"
        assert written == [1, 2]
    finally:
        assert rep.close(timeout=2.0) is True
