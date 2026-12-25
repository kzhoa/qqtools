"""Focused unit regression tests for Round-2 Audit Track R2-C3."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.entry import worker as _worker
from qqtools.plugins.qexp.isolation import contracts as _iso
from qqtools.plugins.qexp.isolation.codec import SchemaCodec
from qqtools.plugins.qexp.project import obligations as _obl
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow_pages
from qqtools.plugins.qexp.projections.ready import index as _ready_idx
from qqtools.plugins.qexp.projections.runner import contracts as _rc
from qqtools.plugins.qexp.projections.runner import engine as _engine
from qqtools.plugins.qexp.projections.runner import handlers_lifecycle as _hl
from qqtools.qexp import progress as _progress

_NOW = datetime(2026, 12, 24, 18, 0, 0, tzinfo=timezone.utc)
_NOW_ISO = "2026-12-24T18:00:00Z"
_DIGEST = _k.Digest("a" * 64)
_PID = _k.ProjectId("proj-r2c3")
_RID = _k.RuntimeId("2" * 64)
_GEN = _k.Incarnation("1" * 32)
_MACHINE = _k.MachineName("m-r2c3")
_TASK = _k.TaskId("a2b3c4d5e6f7")
_ATTEMPT = _k.AttemptId(_TASK, 1)
_TOKEN = _k.FencingToken(1)
_OBL_ID = _k.OperationId("obl-r2c3")


def _binding_key() -> _iso.BindingKey:
    return _iso.BindingKey(runtime_id=_RID, project_id=_PID, binding_gen=_GEN)


def _ack_evidence() -> _iso.LocalCleanupAckEvidence:
    return _iso.LocalCleanupAckEvidence(
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-1",
        receipt_digest=_DIGEST,
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(_ATTEMPT,),
        completed_at=_NOW_ISO,
    )


def _make_obl_request(
    *,
    obligation_id: _k.OperationId | None,
    obligation_kind: str | None,
    acks: tuple[_iso.LocalCleanupAckEvidence, ...] = (),
    binding_enabled: bool = False,
    outbox_continuation: str | None = None,
) -> _iso.PortRequest[_iso.AdvanceObligationStepRequestPayload]:
    return _iso.PortRequest(
        request_id=_k.RequestId("req-1"),
        tx_id=_k.TxId("tx-1"),
        operation_kind=_iso.OperationKind.ADVANCE_OBLIGATION_STEP,
        binding_key=_binding_key(),
        canonical_shared_root="/tmp/shared",
        registry_revision=_k.Revision(1),
        delegator_principal=_k.PrincipalKind.LIVE_AGENT,
        actor_capabilities=_k.effective_capabilities(
            _k.PrincipalKind.WORKER,
            delegator=_k.PrincipalKind.LIVE_AGENT,
        ),
        binding_enabled=binding_enabled,
        source_revisions={},
        payload=_iso.AdvanceObligationStepRequestPayload(
            obligation_id=obligation_id,
            obligation_kind=obligation_kind,
            generation=_k.Generation(1) if obligation_id is not None else None,
            phase="local_cleanup" if obligation_id is not None else None,
            draining_only=True,
            completed_local_cleanup_acks=acks,
            outbox_continuation=outbox_continuation,
        ),
    )


# ---------------------------------------------------------------------------
# R2-1: CoW GC live-set digest & collection_complete guard
# ---------------------------------------------------------------------------


def test_r2_1_gc_live_set_rejects_partial_or_tampered_scratch(tmp_path: Path) -> None:
    durable = _s.DurableStore()
    man_rel = "manifests/m0001.json"
    man_dig = "b" * 64
    inc = "c" * 32
    full_live = {man_rel, "pages/p0001.json", "pages/p0002.json"}

    digest = _hl._save_gc_live_set(
        tmp_path,
        durable,
        full_live,
        [],
        manifest_rel=man_rel,
        manifest_digest=man_dig,
        incarnation=inc,
        collection_complete=True,
    )
    loaded = _hl._load_gc_live_set(
        tmp_path,
        durable,
        manifest_rel=man_rel,
        manifest_digest=man_dig,
        incarnation=inc,
        require_complete=True,
        expected_digest=digest,
    )
    assert loaded == (full_live, [])

    # Pass B replaces the shared scratch with an incomplete partial live set.
    partial_digest = _hl._save_gc_live_set(
        tmp_path,
        durable,
        {man_rel, "pages/p0001.json"},
        [],
        manifest_rel=man_rel,
        manifest_digest=man_dig,
        incarnation=inc,
        collection_complete=False,
    )
    assert partial_digest != digest
    assert (
        _hl._load_gc_live_set(
            tmp_path,
            durable,
            manifest_rel=man_rel,
            manifest_digest=man_dig,
            incarnation=inc,
            require_complete=True,
            expected_digest=digest,
        )
        is None
    )
    # Resumed collect cursor (page_ref_idx > 0) with missing or mismatched live_set_digest is rejected.
    assert (
        _hl._load_gc_live_set(
            tmp_path,
            durable,
            manifest_rel=man_rel,
            manifest_digest=man_dig,
            incarnation=inc,
            require_complete=False,
            expected_digest="f" * 64,
        )
        is None
    )


def test_r2_1_sweep_restarts_collect_when_resumed_cursor_missing_live_set_digest(tmp_path: Path) -> None:
    from qqtools.plugins.qexp import project as _proj
    from qqtools.plugins.qexp.projections import coverage as _cov

    durable = _s.DurableStore()
    layout = _proj.ProjectLayout(tmp_path / "proj")
    scope_key = _k.ScopeKey("dep:03")
    base_dir = _cov.default_leaf_base_dir(layout, scope_key)
    cow = _cov.CowPageStore(base_dir, project_id=_PID, domain="dependency", scope_key=scope_key, storage=durable)
    ref = cow.write_page(
        incarnation=_GEN.value,
        page_rev=1,
        page_index=0,
        entries=({"task_id": "t-0001"},),
        min_key=("t-0001",),
        max_key=("t-0001",),
    )
    man_rel, man_digest = cow.write_manifest(incarnation=_GEN.value, rev=1, page_refs=(ref,))
    fence = SimpleNamespace(view_root=man_rel, view_root_digest=man_digest, scope_incarnation=_GEN)

    class _NoopCM:
        acquired = True

        def __enter__(self) -> _NoopCM:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    locks = MagicMock()
    locks.shared.return_value = _NoopCM()
    locks.hierarchy.exclusive.return_value = _NoopCM()
    reader = MagicMock()
    reader.read_scope_fence.return_value = fence
    ctx = SimpleNamespace(
        project_id=_PID,
        layout=layout,
        local_machine_name=_MACHINE,
        store=SimpleNamespace(locks=locks),
        reader=reader,
        now_utc=lambda: _NOW,
    )
    # Write a partial scratch missing the live page while cursor claims resumed collect (page_ref_idx=1) with no digest.
    _hl._save_gc_live_set(
        base_dir,
        durable,
        {man_rel},
        [],
        manifest_rel=man_rel,
        manifest_digest=man_digest.value,
        incarnation=_GEN.value,
        collection_complete=False,
    )
    resumed_cursor: dict[str, object] = {
        "scope": scope_key.value,
        "manifest_rel": man_rel,
        "manifest_digest": man_digest.value,
        "incarnation": _GEN.value,
        "phase": "collect",
        "page_ref_idx": 1,
        "live_set_digest": None,
        "collection_complete": False,
    }
    budget = _k.WorkBudget(
        _k.WorkBudgetPolicy(items_limit=64, operations_limit=128, bytes_limit=4 * 1024 * 1024, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    _deleted, exhausted = _hl._sweep_cow_pages(ctx, scope_key, durable, budget, 0.0, 1, scope_cursor=resumed_cursor)
    assert not exhausted
    assert resumed_cursor == {}
    assert not (base_dir / ".gc-live-set.json").exists()
    # The live page MUST survive because resumed collect without live_set_digest restarted collection cleanly!
    assert (base_dir / ref.page_path).exists()


# ---------------------------------------------------------------------------
# R2-3: Allow canonical task_cleanup acks on disabled bindings
# ---------------------------------------------------------------------------


def test_r2_3_disabled_binding_allows_pinned_task_cleanup_ack_only() -> None:
    contract = _iso.OPERATION_CONTRACTS[_iso.OperationKind.ADVANCE_OBLIGATION_STEP]

    # Allowed: pinned obligation_id + non-empty cleanup ack evidence.
    good = _make_obl_request(
        obligation_id=_OBL_ID,
        obligation_kind="task_cleanup",
        acks=(_ack_evidence(),),
        binding_enabled=False,
    )
    _iso.validate_port_request(good, contract=contract)

    # Rejected: unpinned or missing evidence.
    no_id = _make_obl_request(
        obligation_id=None,
        obligation_kind="task_cleanup",
        acks=(_ack_evidence(),),
        binding_enabled=False,
    )
    with pytest.raises(_iso.ContractViolationError):
        _iso.validate_port_request(no_id, contract=contract)

    no_ack = _make_obl_request(
        obligation_id=_OBL_ID,
        obligation_kind="task_cleanup",
        acks=(),
        binding_enabled=False,
    )
    with pytest.raises(_iso.ContractViolationError):
        _iso.validate_port_request(no_ack, contract=contract)

    # Worker guard agrees.
    entry = SimpleNamespace(
        in_recovery=False,
        enabled=False,
        project_id=_PID,
        canonical_shared_root="/tmp/shared",
        revision=_k.Revision(1),
    )
    guard = _worker.StorageBindingAuthorityGuard.__new__(_worker.StorageBindingAuthorityGuard)
    guard._load = lambda _bk: entry  # type: ignore[method-assign]
    guard.verify_before_write(
        SimpleNamespace(
            runtime_id=_RID,
            binding_key=_binding_key(),
            canonical_shared_root="/tmp/shared",
            registry_revision=_k.Revision(1),
            operation_kind=_iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            payload=good.payload,
        )
    )
    with pytest.raises(_worker.BindingAuthorityFenced):
        guard.verify_before_write(
            SimpleNamespace(
                runtime_id=_RID,
                binding_key=_binding_key(),
                canonical_shared_root="/tmp/shared",
                registry_revision=_k.Revision(1),
                operation_kind=_iso.OperationKind.ADVANCE_OBLIGATION_STEP,
                payload=no_ack.payload,
            )
        )


# ---------------------------------------------------------------------------
# R2-5: Outbox selection preserves winner continuation when settlement headroom exhausted
# ---------------------------------------------------------------------------


def test_r2_5_engine_preserves_winner_continuation_on_low_settlement_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp import project as _proj

    durable = _s.DurableStore()
    store = _proj.ProjectStore(tmp_path, storage=durable)
    store.initialize_project(
        project_id=_PID,
        actor=_k.VerifiedActor.for_principal(_k.PrincipalKind.CLI, machine_name=_MACHINE),
        updated_at=_NOW,
    )
    layout = store.layout
    worker_actor = _k.VerifiedActor.for_principal(
        _k.PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=_k.PrincipalKind.LIVE_AGENT,
        runtime_id=_RID,
        executor_epoch=_k.Epoch(1),
        registration_generation=_GEN,
    )
    obl_store = _obl.ObligationStore(layout, storage=durable, locks=store.locks)
    obl_store.enqueue_obligation(
        obligation_id=_OBL_ID,
        obligation_kind="closed_gc",
        target_id="proj-r2c3",
        payload={"scope_keys": []},
        due_at=_NOW_ISO,
        tx_id=_k.TxId("tx-enq-1"),
        actor=worker_actor,
        created_at=_NOW_ISO,
    )

    # Real selection returns the exact winner checkpoint in sel.continuation (zero second outbox read).
    sel = store.select_due_obligation(now_utc=_NOW)
    assert sel.status == "selected"
    assert sel.record is not None and sel.record.obligation_id == _OBL_ID
    assert sel.continuation is not None
    assert sel.continuation.best_slot_id == _OBL_ID
    assert sel.continuation.outbox_rev == sel.outbox_rev
    assert sel.continuation.next_page_pos == store.reader.read_obligation_outbox(ensure_durable=False).page_count

    # Engine preserves sel.continuation verbatim when settlement headroom is exhausted.
    ctx = _rc.RunnerContext(
        project_id=_PID,
        layout=layout,
        local_machine_name=_MACHINE,
        store=store,
        reader=store.reader,
        now_utc=lambda: _NOW,
    )
    low_budget = _k.WorkBudget(
        _k.WorkBudgetPolicy(items_limit=64, operations_limit=256, bytes_limit=256 * 1024, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    res = low_budget.reserve(max_operations=10, max_bytes=220 * 1024)
    assert res is not None
    res.commit(actual_operations=10, actual_bytes=220 * 1024)

    p2_called = False

    def _fail_p2(*_args: object, **_kw: object) -> None:
        nonlocal p2_called
        p2_called = True
        raise AssertionError("Phase 2 must not execute when settlement headroom is exhausted")

    monkeypatch.setattr(_engine, "_dispatch_phase2", _fail_p2)
    report = _engine.ObligationRunner().advance_step(ctx, low_budget, actor=worker_actor)
    assert not p2_called
    assert report.wait_scope is _k.WaitScope.BUDGET_EXHAUSTED
    assert report.select_continuation is not None
    assert report.select_continuation.cursor == sel.continuation

    # Real second-turn resumption and retirement through ObligationRunner.advance_step(..., select_continuation=...).
    fresh_budget = _k.WorkBudget(
        _k.WorkBudgetPolicy(items_limit=64, operations_limit=256, bytes_limit=256 * 1024, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    monkeypatch.setattr(
        _engine,
        "_dispatch_phase2",
        lambda *_a, **_kw: _engine._Phase2Normalized(
            next_state="COMPLETED",
            next_phase="done",
            next_cursor={},
            progress_scope=_k.ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=_k.WaitScope.NONE,
            items_processed=1,
            idle_blocking=False,
            already_terminal=False,
            skip_shared_commit=False,
            local_cleanup_intent=None,
            retirement_proof={"kind": "test"},
            payload_updates=None,
            reason=None,
        ),
    )
    report2 = _engine.ObligationRunner().advance_step(
        ctx,
        fresh_budget,
        actor=worker_actor,
        select_continuation=report.select_continuation,
    )
    assert report2.obligation_id == _OBL_ID
    assert report2.shared_write_committed is True
    assert report2.shared_write_effect is _k.EffectStatus.COMMITTED
    assert report2.progress_scope is _k.ProgressScope.OUTBOX_DRAINED
    assert report2.tail_proof.confirmed_global_empty is True


# ---------------------------------------------------------------------------
# R2-6: Wire round-trip for outbox_continuation
# ---------------------------------------------------------------------------


def test_r2_6_outbox_continuation_wire_roundtrip_and_scope_validation() -> None:
    import json

    scope_sig = (_RID.value, _PID.value, _GEN.value, False, None, False)
    cur = _obl.OutboxScanCursor(
        outbox_rev=_k.Revision(5),
        cell_incarnation=_GEN,
        pending_sync_digest=None,
        next_page_pos=2,
        page_slot_offset=1,
        mode="select",
        inputs_digest=_DIGEST,
        seen_pending=True,
        best_rank=(0, _NOW_ISO, 4),
        best_slot_id=_OBL_ID,
    )
    sel_cont = _rc.OutboxScanContinuation(cursor=cur, now_utc=_NOW, deferrals_digest="d" * 64)
    encoded = _worker._encode_outbox_continuation(scope_sig, sel_cont, None)
    assert encoded is not None

    req = _make_obl_request(
        obligation_id=None,
        obligation_kind=None,
        binding_enabled=True,
        outbox_continuation=encoded,
    )
    codec = SchemaCodec()
    raw = codec.encode_bytes(_iso.AdvanceObligationStepRequestPayload, req.payload, max_bytes=65536)
    decoded_payload = codec.decode_bytes(_iso.AdvanceObligationStepRequestPayload, raw, max_bytes=65536)
    assert decoded_payload.outbox_continuation == encoded

    got_sel, got_tail = _worker._decode_outbox_continuation(decoded_payload.outbox_continuation, scope_sig)
    assert got_tail is None
    assert got_sel == sel_cont

    # Wrong project_id, wrong draining flag, or malformed JSON safely returns (None, None).
    assert _worker._decode_outbox_continuation(encoded, (_RID.value, "other-proj", _GEN.value, False, None, False)) == (
        None,
        None,
    )
    assert _worker._decode_outbox_continuation(encoded, (_RID.value, _PID.value, _GEN.value, True, None, False)) == (
        None,
        None,
    )
    assert _worker._decode_outbox_continuation("{bad json", scope_sig) == (None, None)

    # Strict type enforcement: reject string bool / string int / wrong mode / unpaired index ref.
    doc = json.loads(encoded)
    bad_bool = json.loads(json.dumps(doc))
    bad_bool["select"]["cursor"]["seen_pending"] = "false"
    assert _worker._decode_outbox_continuation(json.dumps(bad_bool), scope_sig) == (None, None)
    bad_int = json.loads(json.dumps(doc))
    bad_int["select"]["cursor"]["next_page_pos"] = "2"
    assert _worker._decode_outbox_continuation(json.dumps(bad_int), scope_sig) == (None, None)
    bad_mode = json.loads(json.dumps(doc))
    bad_mode["select"]["cursor"]["mode"] = "tail"
    assert _worker._decode_outbox_continuation(json.dumps(bad_mode), scope_sig) == (None, None)
    bad_idx = json.loads(json.dumps(doc))
    bad_idx["select"]["cursor"]["index_page_ref"] = "index/p0.json"
    assert _worker._decode_outbox_continuation(json.dumps(bad_idx), scope_sig) == (None, None)
    bad_ts = json.loads(json.dumps(doc))
    bad_ts["select"]["cursor"]["best_rank"] = [0, "not-a-utc-timestamp", 4]
    assert _worker._decode_outbox_continuation(json.dumps(bad_ts), scope_sig) == (None, None)


# ---------------------------------------------------------------------------
# R2-7: Ready rebuild never finalizes before all emitted buckets are loaded
# ---------------------------------------------------------------------------


def test_r2_7_ready_rebuild_finalize_yields_when_loaded_any_is_false(monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.project.scope_fence import ScopeEvidence

    cand = _cow_pages.CowCandidateState(
        candidate_gen="cand-0001",
        target_rev=1,
        incarnation=_GEN.value,
        pages_written=1,
        entries_written=1,
        source_evidence_digest=_DIGEST,
        source_scope_rev=1,
        page_refs_chain_digest=_DIGEST,
    )
    scope_ev = ScopeEvidence(
        scope_key=_k.ScopeKey("ready:machine.m-r2c3"),
        exists=True,
        scope_incarnation=_GEN,
        cell_incarnation=_GEN,
        rev=1,
        covered_rev=1,
        view_root="manifests/m1.json",
        view_root_digest=_DIGEST,
        domain_meta_digest=_DIGEST,
        pending_count=0,
        pending_digest=_DIGEST,
    )
    cursor = _ready_idx.ReadyRebuildCursor(
        phase="finalize",
        owner_key="machine.m-r2c3",
        scope_evidence=scope_ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_run_page=1,
        emit_run_total_pages=1,
        emit_bucket_count=1,
        emit_done=True,
        finalize_slice_idx=0,
    )
    monkeypatch.setattr(_ready_idx, "_read_candidate_json", lambda *_a, **_kw: {"page_count": 1})

    # Budget has only 1 op remaining (< 2 ops required to load + persist a slice),
    # so the catalog loop breaks immediately with loaded_any=False.
    budget = _k.WorkBudget(
        _k.WorkBudgetPolicy(
            items_limit=64,
            operations_limit=1,
            bytes_limit=100 * 1024,
            soft_deadline_ms=5000,
        ),
        clock_ns=time.monotonic_ns,
    )
    idx = _ready_idx.ReadyIndex.__new__(_ready_idx.ReadyIndex)
    finalize_called = False

    class _FakeBuilder:
        def __init__(self, _cow: object) -> None:
            pass

        def finalize_manifest(self, *_args: object, **_kw: object) -> None:
            nonlocal finalize_called
            finalize_called = True
            raise AssertionError("finalize_manifest must not be called before all emitted buckets are accumulated")

    monkeypatch.setattr(_cow_pages, "CowCandidateBuilder", _FakeBuilder)
    result = idx._rebuild_step_finalize(
        _k.ScopeKey("ready:machine.m-r2c3"),
        cursor,
        MagicMock(),
        budget=budget,
        checkpoint_refs=4,
    )
    assert not finalize_called
    assert result.status == "incomplete"
    assert result.cursor is not None
    assert result.cursor.phase == "finalize"
    assert result.cursor.finalize_slice_idx == 0


# ---------------------------------------------------------------------------
# R2-9: Gather fallback preserves COMMITTED effect after committed obligation write
# ---------------------------------------------------------------------------


def test_r2_9_gather_fallback_preserves_committed_effect(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    report = SimpleNamespace(
        obligation_id=_OBL_ID,
        progress_scope=_k.ProgressScope.OUTBOX_DRAINED,
        wait_scope=_k.WaitScope.NONE,
        next_cursor=None,
        tail_proof=SimpleNamespace(more=False, idle_blocking=False),
        local_cleanup_intent=None,
        shared_write_effect=_k.EffectStatus.COMMITTED,
        reason=None,
        select_continuation=None,
        tail_continuation=None,
    )
    monkeypatch.setattr(_worker._pj, "RunnerContext", lambda **_kw: SimpleNamespace(**_kw))
    monkeypatch.setattr(_worker._pj.ObligationRunner, "advance_step", lambda *_a, **_kw: report)
    monkeypatch.setattr(_worker, "_maybe_reconcile_gather_maintenance", lambda *_a, **_kw: (None, True))

    ctx = SimpleNamespace(
        binding_key=_binding_key(),
        machine_name=_MACHINE,
        binding_state="enabled",
        runtime_root=tmp_path,
        outbox_continuations=None,
        store=SimpleNamespace(
            layout=MagicMock(),
            reader=MagicMock(),
            locks=SimpleNamespace(hierarchy=MagicMock()),
            read_obligation_outbox=lambda **_kw: SimpleNamespace(rev=_k.Revision(11)),
        ),
        actor=_k.VerifiedActor.for_principal(
            _k.PrincipalKind.WORKER,
            machine_name=_MACHINE,
            delegator=_k.PrincipalKind.LIVE_AGENT,
            runtime_id=_RID,
            executor_epoch=_k.Epoch(1),
            registration_generation=_GEN,
        ),
        mutation_fence=MagicMock(),
    )
    payload = _iso.AdvanceObligationStepRequestPayload(
        obligation_id=None,
        obligation_kind=None,
        generation=None,
        phase=None,
        gather_maintenance_task_id=_TASK.value,
    )
    envelope = SimpleNamespace(payload=payload)
    budget = _k.WorkBudget(
        _k.WorkBudgetPolicy(items_limit=64, operations_limit=64, bytes_limit=256 * 1024, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    res = _worker._handle_advance_obligation(ctx, envelope, budget)
    assert res.effect_status is _k.EffectStatus.COMMITTED
    assert res.payload.wait_scope is _k.WaitScope.BUDGET_EXHAUSTED
    assert res.payload.more is True
    assert res.payload.obligation_id == _OBL_ID

    # Successful gather reconciliation must also forward wire_cont and outbox_revision.
    cur = _obl.OutboxScanCursor(
        outbox_rev=_k.Revision(11),
        cell_incarnation=_GEN,
        pending_sync_digest=None,
        next_page_pos=1,
        mode="select",
        inputs_digest=_DIGEST,
    )
    sel_cont = _rc.OutboxScanContinuation(cursor=cur, now_utc=_NOW, deferrals_digest="d" * 64)
    report_ok = SimpleNamespace(
        obligation_id=None,
        progress_scope=_k.ProgressScope.NONE,
        wait_scope=_k.WaitScope.BUDGET_EXHAUSTED,
        next_cursor=None,
        tail_proof=SimpleNamespace(more=True, idle_blocking=True, outbox_rev=_k.Revision(11)),
        local_cleanup_intent=None,
        shared_write_effect=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=None,
        select_continuation=sel_cont,
        tail_continuation=None,
    )
    monkeypatch.setattr(_worker._pj.ObligationRunner, "advance_step", lambda *_a, **_kw: report_ok)
    monkeypatch.setattr(
        _worker,
        "_maybe_reconcile_gather_maintenance",
        lambda *_a, **_kw: (_k.ReasonRef("projections", "gather_recovery_released_to_idle"), False),
    )
    res_ok = _worker._handle_advance_obligation(ctx, envelope, budget)
    assert res_ok.effect_status is _k.EffectStatus.COMMITTED
    assert res_ok.payload.outbox_continuation is not None
    assert res_ok.payload.outbox_revision == 11


# ---------------------------------------------------------------------------
# C2-10: Detached-attempt termination ack passes payload.process_identity
# ---------------------------------------------------------------------------


def test_c2_10_termination_signal_uses_payload_process_identity_when_current_attempt_none() -> None:
    proc_id = _k.ProcessIdentity(
        host_id=_k.HostId("3" * 32),
        boot_id=_k.BootId("44444444-4444-4444-4444-444444444444"),
        pid_ns=4026531836,
        wrapper_pid=4242,
        wrapper_start_ticks=999,
        process_group_id=4242,
        process_group_start_ticks=999,
    )
    payload = _iso.CommitTerminationSignalRequestPayload(
        task_id=_TASK,
        attempt_id=_ATTEMPT,
        fencing_token=_TOKEN,
        signal_kind="sigterm",
        decision_id=_k.OperationId("dec-1"),
        requested_at=_NOW_ISO,
        process_identity=proc_id,
    )
    codec = SchemaCodec()
    raw = codec.encode_bytes(_iso.CommitTerminationSignalRequestPayload, payload, max_bytes=65536)
    decoded = codec.decode_bytes(_iso.CommitTerminationSignalRequestPayload, raw, max_bytes=65536)
    assert decoded.process_identity == proc_id

    captured: list[object] = []

    def _commit_term(req: object, **_kw: object) -> SimpleNamespace:
        captured.append(req)
        return SimpleNamespace(status="committed", task=SimpleNamespace(rev=_k.Revision(3)), reason=None)

    store = SimpleNamespace(
        reader=SimpleNamespace(read_task=lambda *_a, **_kw: SimpleNamespace(current_attempt=None)),
        commit_termination_signal=_commit_term,
    )
    ctx = SimpleNamespace(
        store=store,
        actor=_k.VerifiedActor.for_principal(
            _k.PrincipalKind.WORKER,
            machine_name=_MACHINE,
            delegator=_k.PrincipalKind.LIVE_AGENT,
            runtime_id=_RID,
            executor_epoch=_k.Epoch(1),
            registration_generation=_GEN,
        ),
        mutation_fence=MagicMock(),
    )
    envelope = SimpleNamespace(payload=decoded, tx_id=_k.TxId("tx-term-1"))
    budget = _k.WorkBudget(
        _k.WorkBudgetPolicy(items_limit=8, operations_limit=8, bytes_limit=65536, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    res = _worker._handle_termination_signal(ctx, envelope, budget)
    assert res.effect_status is _k.EffectStatus.COMMITTED
    assert len(captured) == 1
    assert captured[0].process_identity == proc_id  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# R2-2 & R2-4: ObserveScopeState carries min_aggregation_needed & outbox_revision
# ---------------------------------------------------------------------------


def test_r2_2_r2_4_observe_scope_populates_min_agg_and_outbox_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _iso.ObserveScopeStateResponsePayload(
        scope_kind="primary_demand",
        verdict=_k.ProofVerdict.VERIFIED,
        min_aggregation_needed=4,
        outbox_revision=12,
        sampled_free_gpu_count=2,
        sampled_free_cpu_count=4,
    )
    codec = SchemaCodec()
    raw = codec.encode_bytes(_iso.ObserveScopeStateResponsePayload, payload, max_bytes=65536)
    decoded = codec.decode_bytes(_iso.ObserveScopeStateResponsePayload, raw, max_bytes=65536)
    assert decoded.min_aggregation_needed == 4
    assert decoded.outbox_revision == 12
    assert decoded.sampled_free_gpu_count == 2
    assert decoded.sampled_free_cpu_count == 4

    fake_view = SimpleNamespace(unreserved_gpu_capacity=2, unreserved_cpu_capacity=4)
    fake_demand = SimpleNamespace(
        state=_k.PrimaryDemandState.NO_PRIMARY_DEMAND,
        reason=None,
        coverage_proof=SimpleNamespace(proof_digest=_DIGEST),
        witness=SimpleNamespace(min_aggregation_needed=4),
    )
    monkeypatch.setattr(_worker, "_build_machine_view", lambda _ctx: fake_view)
    monkeypatch.setattr(
        _worker,
        "_make_queue_engine",
        lambda _ctx: SimpleNamespace(probe_primary_demand=lambda *_a, **_kw: fake_demand),
    )
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("m1"),
        store=SimpleNamespace(
            reader=SimpleNamespace(
                read_obligation_outbox=lambda **_kw: SimpleNamespace(rev=_k.Revision(19)),
                read_gather_slot=lambda *_a, **_kw: None,
            )
        ),
    )
    req_env = SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(scope_kind="primary_demand", scope_keys=("gpu",))
    )
    budget = _k.WorkBudget(
        _k.WorkBudgetPolicy(items_limit=8, operations_limit=8, bytes_limit=65536, soft_deadline_ms=5000),
        clock_ns=time.monotonic_ns,
    )
    res = _worker._handle_observe_scope(ctx, req_env, budget)
    assert res.payload.min_aggregation_needed == 4
    assert res.payload.outbox_revision == 19
    assert res.payload.sampled_free_gpu_count == 2
    assert res.payload.sampled_free_cpu_count == 4


# ---------------------------------------------------------------------------
# R2-10 & R2-14: SDK single-writer startup flag & mutable scalar snapshot
# ---------------------------------------------------------------------------


def test_r2_10_reporter_not_replaceable_while_starting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rep = _progress._Reporter(tmp_path / "progress.json", interval_seconds=10.0, detail=True)
    saw_starting_non_replaceable: list[bool] = []

    class _FakeThread:
        def __init__(self, **_kw: object) -> None:
            pass

        def start(self) -> None:
            saw_starting_non_replaceable.append(not rep.replaceable())
            raise RuntimeError("boom")

        def is_alive(self) -> bool:
            return False

    monkeypatch.setattr(threading, "Thread", _FakeThread)
    ok = rep.offer(stage="train", current=1, total=10, unit="step", message=None, metrics=None, overall=None)
    assert ok is False
    assert saw_starting_non_replaceable == [True]
    assert rep._starting is False
    assert rep._thread is None


def test_r2_10_concurrent_singleton_startup_uses_single_reporter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_thread = threading.Thread
    entered_start = threading.Event()
    release_start = threading.Event()
    start_calls = 0

    class _BarrierThread:
        def __init__(self, **_kw: object) -> None:
            self._alive = False

        def start(self) -> None:
            nonlocal start_calls
            start_calls += 1
            entered_start.set()
            release_start.wait(timeout=2.0)
            self._alive = True

        def is_alive(self) -> bool:
            return self._alive

    monkeypatch.setenv("QEXP_PROGRESS_PATH", str(tmp_path / "progress.json"))
    monkeypatch.setattr(_progress, "_reporter", None)
    monkeypatch.setattr(_progress, "_forked_child", False)
    monkeypatch.setattr(threading, "Thread", _BarrierThread)
    seen: list[object] = []
    try:
        rep1 = _progress._get_reporter()
        assert rep1 is not None

        def _caller1() -> None:
            rep1.offer(stage="train", current=1, total=10, unit="step", message=None, metrics=None, overall=None)

        t1 = real_thread(target=_caller1)
        t1.start()
        assert entered_start.wait(timeout=2.0)
        # Second caller arrives while first caller is inside Thread.start() (before is_alive() becomes True).
        seen.append(_progress._get_reporter())
        assert rep1.replaceable() is False
        release_start.set()
        t1.join(timeout=2.0)

        assert seen == [rep1]
        assert start_calls == 1
    finally:
        release_start.set()
        monkeypatch.setattr(_progress, "_reporter", None)


def test_r2_14_throttled_fast_slot_snapshots_mutable_scalar(tmp_path: Path) -> None:
    class _MutableNumpyScalar:
        __module__ = "numpy"
        ndim = 0
        dtype = SimpleNamespace(kind="i")

        def __init__(self, value: int) -> None:
            self.value = value

        def item(self) -> int:
            return self.value

    rep = _progress._Reporter(tmp_path / "progress.json", interval_seconds=60.0, detail=True)
    rep._last_stage = "train"
    rep._thread = object()  # type: ignore[assignment]
    rep._next_due = float("inf")

    scalar = _MutableNumpyScalar(12)
    accepted = rep.offer(
        stage="train",
        current=1,
        total=10,
        unit="step",
        message=None,
        metrics={"loss_step": scalar, "ok": 3},
        overall=None,
    )
    assert accepted is True
    scalar.value = 57
    assert rep._fast_slot is not None
    assert rep._fast_slot[5] == {"loss_step": 12, "ok": 3}
