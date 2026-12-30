"""Regression tests for Astra High final audit findings R2, R3, R4, R7, and R10 (worker side)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp import entry as _entry
from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import project as _p
from qqtools.plugins.qexp import projections as _pj
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.entry import worker as _worker
from qqtools.plugins.qexp.project.obligations import OutboxScanCursor
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.ready import index as _ready_index
from qqtools.plugins.qexp.projections.runner import contracts as _rc
from qqtools.plugins.qexp.projections.runner import engine as _engine
from qqtools.plugins.qexp.projections.runner import handlers_lifecycle as _hl

_NOW = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_ZERO_DIGEST = _k.Digest("0" * 64)
_PID = _k.ProjectId("proj-f3")
_MACHINE = _k.MachineName("m-f3")
_RUNTIME = _k.RuntimeId("b" * 64)
_GEN = _k.Incarnation("c" * 32)


def _worker_actor() -> _k.VerifiedActor:
    return _k.VerifiedActor.for_principal(
        _k.PrincipalKind.WORKER,
        machine_name=_MACHINE,
        delegator=_k.PrincipalKind.LIVE_AGENT,
        runtime_id=_RUNTIME,
        executor_epoch=_k.Epoch(1),
        registration_generation=_GEN,
        capabilities=(_k.PrincipalCapabilities.ADVANCE_OBLIGATION | _k.PrincipalCapabilities.MUTATE_REGISTRATION),
    )


def _budget(items: int = 64, ops: int = 256, bytes_limit: int = 4 * 1024 * 1024) -> _k.WorkBudget:
    return _k.WorkBudget(
        _k.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=bytes_limit,
            soft_deadline_ms=30_000,
        ),
        clock_ns=time.monotonic_ns,
    )


def _make_cursor(mode: str = "select", page_pos: int = 1) -> OutboxScanCursor:
    return OutboxScanCursor(
        outbox_rev=_k.Revision(3),
        cell_incarnation=_GEN,
        pending_sync_digest=None,
        next_page_pos=page_pos,
        page_slot_offset=0,
        mode=mode,  # type: ignore[arg-type]
        inputs_digest=_k.Digest("a" * 64),
    )


def _make_runner_ctx(
    *,
    layout: _p.ProjectLayout,
    store: object,
    reader: object,
    now_utc: object,
    locks: object = None,
) -> _rc.RunnerContext:
    ctx = object.__new__(_rc.RunnerContext)
    object.__setattr__(ctx, "project_id", _PID)
    object.__setattr__(ctx, "layout", layout)
    object.__setattr__(ctx, "local_machine_name", _MACHINE)
    object.__setattr__(ctx, "store", store)
    object.__setattr__(ctx, "reader", reader)
    object.__setattr__(ctx, "now_utc", now_utc)
    object.__setattr__(ctx, "local_eligibility_path", None)
    object.__setattr__(ctx, "locks", locks)
    object.__setattr__(ctx, "draining_only", False)
    object.__setattr__(ctx, "mutation_fence", None)
    object.__setattr__(ctx, "coverage_verifier", None)
    return ctx


def _write_registry(runtime_root: Path, shared_root: Path, *, gen: str = "inc-1") -> None:
    runtime_root.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": 2,
        "revision": 1,
        "bindings": [
            {
                "project_id": _PID.value,
                "shared_root": os.fspath(shared_root.resolve()),
                "machine_name": _MACHINE.value,
                "enabled": True,
                "binding_generation": gen,
                "runtime_id": _RUNTIME.value,
                "runtime_root": os.fspath(runtime_root.resolve()),
                "recovery_operation_id": None,
                "recovery_previous_generation": None,
                "recovery_confirmed_at": None,
            }
        ],
        "active_recoveries": {},
    }
    (runtime_root / _worker.REGISTRY_FILENAME).write_text(json.dumps(doc), encoding="utf-8")


# ---------------------------------------------------------------------------
# R2: Resumable outbox selection & tail continuations
# ---------------------------------------------------------------------------


def test_r2_runner_forwards_and_returns_select_and_tail_continuations() -> None:
    sel_cur_1 = _make_cursor("select", page_pos=1)
    tail_cur_1 = _make_cursor("tail", page_pos=2)

    store = MagicMock()
    store.locks.assert_stack_empty = MagicMock()
    store.locks.hierarchy = MagicMock()
    store.locks.hierarchy.assert_stack_empty = MagicMock()
    store.select_due_obligation.side_effect = [
        _p.ObligationSelection("incomplete", None, None, _k.Revision(3), None, None, sel_cur_1, True),
        _p.ObligationSelection("empty", None, None, _k.Revision(3), None, None, None, False),
    ]
    store.confirm_outbox_tail.side_effect = [
        _p.OutboxTailProof(True, True, False, _k.Revision(3), 10, 0, None, tail_cur_1, True),
        _p.OutboxTailProof(False, False, True, _k.Revision(3), 0, 0, None, None, False),
    ]

    clock_calls = [datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)]
    ctx = _make_runner_ctx(
        layout=_p.ProjectLayout(Path("/tmp/nonexistent-f3-r2")),
        store=store,
        reader=MagicMock(),
        now_utc=lambda: clock_calls[0],
        locks=store.locks.hierarchy,
    )
    runner = _engine.ObligationRunner()
    actor = _worker_actor()

    rep1 = runner.advance_step(ctx, _budget(), actor=actor)
    assert rep1.wait_scope is _k.WaitScope.BUDGET_EXHAUSTED
    assert rep1.select_continuation is not None
    assert rep1.select_continuation.cursor == sel_cur_1
    assert rep1.select_continuation.now_utc == clock_calls[0]
    assert rep1.tail_continuation is not None
    assert rep1.tail_continuation.cursor == tail_cur_1

    # Advance wall clock: runner MUST preserve the frozen continuation timestamp.
    clock_calls[0] = datetime(2026, 12, 24, 12, 5, 0, tzinfo=timezone.utc)
    rep2 = runner.advance_step(
        ctx,
        _budget(),
        actor=actor,
        select_continuation=rep1.select_continuation,
        tail_continuation=rep1.tail_continuation,
    )
    assert rep2.progress_scope is _k.ProgressScope.OUTBOX_DRAINED
    assert rep2.select_continuation is None
    assert rep2.tail_continuation is None

    sel_kwargs = store.select_due_obligation.call_args_list[1].kwargs
    assert sel_kwargs["cursor"] == sel_cur_1
    assert sel_kwargs["now_utc"] == rep1.select_continuation.now_utc
    tail_kwargs = store.confirm_outbox_tail.call_args_list[1].kwargs
    assert tail_kwargs["cursor"] == tail_cur_1
    assert tail_kwargs["now_utc"] == rep1.tail_continuation.now_utc


def test_r2_worker_handler_retains_per_binding_continuations_across_calls() -> None:
    sel_cur = _make_cursor("select", page_pos=1)
    tail_cur = _make_cursor("tail", page_pos=1)
    seen_sel: list[object] = []
    seen_tail: list[object] = []

    def _fake_advance(self, ctx, budget, **kwargs):
        seen_sel.append(kwargs.get("select_continuation"))
        seen_tail.append(kwargs.get("tail_continuation"))
        if len(seen_sel) == 1:
            return _rc.ObligationStepReport(
                obligation_id=None,
                progress_scope=_k.ProgressScope.NONE,
                wait_scope=_k.WaitScope.BUDGET_EXHAUSTED,
                tail_proof=_p.OutboxTailProof(True, True, False, _k.Revision(3), 5, 0, None, tail_cur, True),
                shared_write_committed=False,
                select_continuation=_rc.OutboxScanContinuation(sel_cur, _NOW, "d"),
                tail_continuation=_rc.OutboxScanContinuation(tail_cur, _NOW, "d"),
            )
        return _rc.ObligationStepReport(
            obligation_id=None,
            progress_scope=_k.ProgressScope.OUTBOX_DRAINED,
            wait_scope=_k.WaitScope.NONE,
            tail_proof=_p.OutboxTailProof(False, False, True, _k.Revision(3), 0, 0, None, None, False),
            shared_write_committed=False,
        )

    cont_store: dict[str, tuple[tuple[object, ...], object, object]] = {}
    ctx = SimpleNamespace(
        binding_key=_iso.BindingKey(runtime_id=_RUNTIME, project_id=_PID, binding_gen=_GEN),
        machine_name=_MACHINE,
        registration_generation=_GEN,
        binding_state="enabled",
        actor=_worker_actor(),
        mutation_fence=None,
        store=SimpleNamespace(
            layout=_p.ProjectLayout(Path("/tmp/r2w")),
            reader=MagicMock(read_scope_fence=MagicMock(return_value=None)),
            locks=SimpleNamespace(hierarchy=None),
        ),
        runtime_root=None,
        outbox_continuations=cont_store,
    )
    env = SimpleNamespace(
        payload=_iso.AdvanceObligationStepRequestPayload(
            obligation_id=None,
            obligation_kind=None,
            generation=None,
            phase=None,
            expected_cursor=None,
            expected_cursor_digest=None,
            expected_progress_rev=None,
            draining_only=False,
            completed_local_cleanup_acks=(),
            gather_maintenance_task_id=None,
        )
    )
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(_engine.ObligationRunner, "advance_step", _fake_advance)
        monkey.setattr(
            _pj,
            "RunnerContext",
            lambda **kw: _make_runner_ctx(
                layout=kw["layout"], store=kw["store"], reader=kw["reader"], now_utc=kw["now_utc"], locks=kw["locks"]
            ),
        )
        res1 = _worker._handle_advance_obligation(ctx, env, _budget())
        assert res1.effect_status is _k.EffectStatus.PROVEN_NO_EFFECT
        assert _PID.value in cont_store

        res2 = _worker._handle_advance_obligation(ctx, env, _budget())
        assert res2.effect_status is _k.EffectStatus.PROVEN_NO_EFFECT
        assert _PID.value not in cont_store
    finally:
        monkey.undo()

    assert seen_sel[0] is None and seen_sel[1] is not None and seen_sel[1].cursor == sel_cur
    assert seen_tail[0] is None and seen_tail[1] is not None and seen_tail[1].cursor == tail_cur


# ---------------------------------------------------------------------------
# R3: Resumable CoW GC across >=64 live dependency pages
# ---------------------------------------------------------------------------


def test_r3_cow_gc_completes_64_live_dependency_pages_across_fresh_64_item_budgets(tmp_path: Path) -> None:
    durable = _s.DurableStore()
    layout = _p.ProjectLayout(tmp_path / "proj")
    scope_key = _k.ScopeKey("dep:00")
    base_dir = _cov.default_leaf_base_dir(layout, scope_key)
    cow = _cov.CowPageStore(base_dir, project_id=_PID, domain="dependency", scope_key=scope_key, storage=durable)
    page_refs = []
    for i in range(64):
        ref = cow.write_page(
            incarnation=_GEN.value,
            page_rev=1,
            page_index=i,
            entries=({"task_id": f"t-{i:04d}"},),
            min_key=(f"t-{i:04d}",),
            max_key=(f"t-{i:04d}",),
        )
        page_refs.append(ref)
    man_rel, man_digest = cow.write_manifest(
        incarnation=_GEN.value,
        rev=1,
        page_refs=tuple(page_refs),
    )

    fence = SimpleNamespace(
        view_root=man_rel,
        view_root_digest=man_digest,
        scope_incarnation=_GEN,
    )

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
    ctx = _make_runner_ctx(
        layout=layout,
        store=SimpleNamespace(locks=locks),
        reader=reader,
        now_utc=lambda: _NOW,
    )

    scope_cursor: dict[str, object] = {}
    exhausted = True
    attempts = 0
    while exhausted and attempts < 10:
        attempts += 1
        _deleted, exhausted = _hl._sweep_cow_pages(
            ctx,
            scope_key,
            durable,
            _budget(items=64, ops=1024, bytes_limit=8 * 1024 * 1024),
            grace_seconds=0.0,
            retain_manifests=1,
            scope_cursor=scope_cursor,
        )
        if exhausted:
            assert scope_cursor.get("manifest_digest") == man_digest.value
            assert scope_cursor.get("phase") in {"collect", "sweep"}
            # R3: ObligationRecord.cursor MUST stay O(1) without live_paths list.
            assert "live_paths" not in scope_cursor

    assert not exhausted
    assert scope_cursor == {}
    assert not (base_dir / ".gc-live-set.json").exists()
    assert attempts >= 2


def test_r3_cow_gc_restarts_cleanly_when_manifest_digest_changes(tmp_path: Path) -> None:
    durable = _s.DurableStore()
    layout = _p.ProjectLayout(tmp_path / "proj")
    scope_key = _k.ScopeKey("dep:01")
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
    man_rel, man_digest = cow.write_manifest(
        incarnation=_GEN.value,
        rev=1,
        page_refs=(ref,),
    )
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
    ctx = _make_runner_ctx(
        layout=layout,
        store=SimpleNamespace(locks=locks),
        reader=reader,
        now_utc=lambda: _NOW,
    )

    # Stale cursor claiming sweep phase for a different manifest digest MUST restart cleanly.
    stale_cursor: dict[str, object] = {
        "scope": scope_key.value,
        "manifest_rel": man_rel,
        "manifest_digest": "f" * 64,
        "incarnation": _GEN.value,
        "phase": "sweep",
        "live_paths": [],
        "subdir_idx": 2,
    }
    _deleted, exhausted = _hl._sweep_cow_pages(
        ctx, scope_key, durable, _budget(items=64, ops=128), 0.0, 1, scope_cursor=stale_cursor
    )
    assert not exhausted
    assert stale_cursor == {}
    # The live page MUST still exist because stale empty live_paths was discarded!
    assert (base_dir / ref.page_path).exists()


def test_r3_cow_gc_missing_or_corrupt_live_set_restarts_collect_without_deleting_live_pages(tmp_path: Path) -> None:
    durable = _s.DurableStore()
    layout = _p.ProjectLayout(tmp_path / "proj")
    scope_key = _k.ScopeKey("dep:02")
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
    ctx = _make_runner_ctx(layout=layout, store=SimpleNamespace(locks=locks), reader=reader, now_utc=lambda: _NOW)

    # Corrupt scratch file while cursor claims phase="sweep" matching current manifest digest.
    (base_dir / ".gc-live-set.json").write_text("{corrupt", encoding="utf-8")
    sweep_cursor: dict[str, object] = {
        "scope": scope_key.value,
        "manifest_rel": man_rel,
        "manifest_digest": man_digest.value,
        "incarnation": _GEN.value,
        "phase": "sweep",
        "subdir_idx": 0,
    }
    _deleted, exhausted = _hl._sweep_cow_pages(
        ctx, scope_key, durable, _budget(items=64, ops=128), 0.0, 1, scope_cursor=sweep_cursor
    )
    assert not exhausted
    assert sweep_cursor == {}
    assert not (base_dir / ".gc-live-set.json").exists()
    # Live page MUST survive corrupt/missing scratch file during resumed sweep!
    assert (base_dir / ref.page_path).exists()


# ---------------------------------------------------------------------------
# R4: Ready-index rebuild uses TASK_MAX_BYTES (16 KiB) conservative batch sizing
# ---------------------------------------------------------------------------


def test_r4_rebuild_task_est_bytes_uses_task_max_bytes() -> None:
    assert _ready_index._REBUILD_TASK_EST_BYTES == _p.TASK_MAX_BYTES == 16 * 1024


def test_r4_rebuild_232k_sub_budget_makes_forward_progress_with_12k_tasks(tmp_path: Path) -> None:
    """Real behavioral test: 12 KiB task records under 232 KiB budget advance dir_resume_cookie."""
    durable = _s.DurableStore()
    layout = _p.ProjectLayout(tmp_path / "proj")
    layout.tasks_dir.mkdir(parents=True, exist_ok=True)
    # Create 10 synthetic 12 KiB task files.
    task_ids = [f"{i:012d}" for i in range(10)]
    for tid in task_ids:
        tdir = layout.tasks_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "v000001.json").write_bytes(b"{" + b" " * (12 * 1024 - 2) + b"}")

    reader = MagicMock()
    reader.read_task.return_value = None
    store = _ready_index.ReadyIndex(
        layout,
        project_id=_PID,
        reader=reader,
        storage=durable,
        locks=MagicMock(),
    )
    owner_scope = _k.ScopeKey("ready:standalone")
    cow = _cov.CowPageStore(
        _cov.default_leaf_base_dir(layout, owner_scope),
        project_id=_PID,
        domain="ready",
        scope_key=owner_scope,
        storage=durable,
    )
    cursor = object.__new__(_ready_index.ReadyRebuildCursor)
    for k, v in dict(
        phase="scan",
        owner_key="standalone",
        candidate=SimpleNamespace(candidate_gen="cand0001"),
        scope_evidence=None,
        dir_stamp=None,
        dir_resume_cookie=None,
        scan_done=False,
        run_head=0,
        run_tail=0,
        merge_left_page=0,
        merge_left_idx=0,
        merge_right_page=0,
        merge_right_idx=0,
        merge_out_page=0,
        emit_run_page=0,
        emit_run_idx=0,
        emit_run_total_pages=0,
        emit_bucket_count=0,
        emit_slice_pending=False,
        emit_pending_meta=(),
        emit_done=False,
        finalize_slice_idx=0,
        pending_count=0,
        pending_expect_pages=0,
        pending_obs_pages=0,
        pending_resolve_idx=0,
        pending_init_written=0,
        tombstone_scan_idx=0,
        pending_clear_idx=0,
        clear_ids_ready=False,
        group_epoch_digest="",
        group_rev=0,
        worker_set_epoch=0,
        catalog_rev=0,
    ).items():
        object.__setattr__(cursor, k, v)
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(_ready_index.ReadyRebuildCursor, "__post_init__", lambda self: None)
        res = store._rebuild_step_scan(
            owner_scope,
            cursor,
            cow,
            actor=_worker_actor(),
            budget=_budget(items=64, ops=256, bytes_limit=232 * 1024),
            scan_batch_size=None,
        )
    finally:
        monkey.undo()
    assert res.cursor is not None
    # With TASK_MAX_BYTES=16 KiB + dir/spill headroom, batch is bounded and makes forward progress!
    assert res.cursor.dir_resume_cookie is not None
    assert 1 <= reader.read_task.call_count <= 8


# ---------------------------------------------------------------------------
# R7: shared_write_committed distinguishes CAS SUPERSEDED from empty OUTBOX_DRAINED
# ---------------------------------------------------------------------------


def test_r7_superseded_cas_sets_shared_write_committed_true() -> None:
    task_id = _k.TaskId("0123456789ab")
    ob_id = _k.OperationId("ob-gather-1")
    rec = _p.ObligationRecord(
        rev=_k.Revision(1),
        cell_incarnation=_GEN,
        obligation_id=ob_id,
        obligation_kind="gather_recovery",
        target_id=task_id.value,
        generation=_k.Generation(1),
        state="PENDING",
        phase="initial",
        cursor={},
        cursor_digest=_k.Digest(_s.canonical_json_digest({})),
        progress_rev=_k.Revision(1),
        due_at="2026-12-24T12:00:00Z",
        retry_count=0,
        payload={"machine_name": _MACHINE.value, "generation": 1},
        draining_eligible=False,
        idle_blocking=True,
        retirement_proof=None,
        updated_at="2026-12-24T12:00:00Z",
        created_at="2026-12-24T12:00:00Z",
        schema_format=_p.OBLIGATION_SCHEMA_FORMAT,
        wait_scope=None,
    )
    store = MagicMock()
    store.locks.assert_stack_empty = MagicMock()
    store.locks.hierarchy = MagicMock()
    store.locks.hierarchy.assert_stack_empty = MagicMock()
    store.select_due_obligation.return_value = _p.ObligationSelection(
        "selected", rec, None, _k.Revision(2), rec.key, None, None, False
    )
    store.commit_obligation_step.return_value = _p.ObligationStepOutcome("committed", rec, _k.Revision(3), None, None)
    # Another obligation remains pending so tail is NOT OUTBOX_DRAINED.
    store.confirm_outbox_tail.return_value = _p.OutboxTailProof(
        True, True, False, _k.Revision(3), 1, 0, None, None, False
    )

    ctx = _make_runner_ctx(
        layout=_p.ProjectLayout(Path("/tmp/r7")),
        store=store,
        reader=MagicMock(),
        now_utc=lambda: _NOW,
        locks=store.locks.hierarchy,
    )
    fake_wl = _engine.WorkloadStepResult(
        obligation_id=ob_id,
        obligation_kind="gather_recovery",
        status="noop_stale",
        next_phase="superseded",
        next_cursor={},
        progress_scope=_k.ProgressScope.NONE,
        wait_scope=_k.WaitScope.NONE,
        items_processed=0,
        completed=False,
    )
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(_engine, "handle_gather_recovery", lambda *a, **kw: fake_wl)
        rep = _engine.ObligationRunner().advance_step(ctx, _budget(), actor=_worker_actor())
    finally:
        monkey.undo()

    assert rep.progress_scope is _k.ProgressScope.NONE
    assert rep.items_processed == 0
    assert rep.shared_write_committed is True


def test_r7_empty_outbox_drained_sets_shared_write_committed_false() -> None:
    store = MagicMock()
    store.locks.assert_stack_empty = MagicMock()
    store.locks.hierarchy = MagicMock()
    store.locks.hierarchy.assert_stack_empty = MagicMock()
    store.select_due_obligation.return_value = _p.ObligationSelection(
        "empty", None, None, _k.Revision(1), None, None, None, False
    )
    store.confirm_outbox_tail.return_value = _p.OutboxTailProof(
        False, False, True, _k.Revision(1), 0, 0, None, None, False
    )
    ctx = _make_runner_ctx(
        layout=_p.ProjectLayout(Path("/tmp/r7-empty")),
        store=store,
        reader=MagicMock(),
        now_utc=lambda: _NOW,
        locks=store.locks.hierarchy,
    )
    rep = _engine.ObligationRunner().advance_step(ctx, _budget(), actor=_worker_actor())
    assert rep.progress_scope is _k.ProgressScope.OUTBOX_DRAINED
    assert rep.shared_write_committed is False


# ---------------------------------------------------------------------------
# R10 (worker side): expected_revision forwarded when supported by store API
# ---------------------------------------------------------------------------


def test_r10_worker_registration_forwards_expected_revision_and_maps_cas_lost() -> None:
    cas_reason = _p.project_reason(_p.ProjectReasonCode.CAS_CONFLICT)
    current_rec = SimpleNamespace(
        rev=_k.Revision(4),
        registration_generation=_GEN,
        lease_expires_at="2026-12-24T13:00:00Z",
    )
    store = MagicMock()
    store.reader.read_machine_registration.return_value = current_rec
    store.reader.read_lease_policy.return_value = SimpleNamespace(ttl_seconds=60.0)
    store.validate_and_renew_registration.side_effect = _k.ConflictError(
        "registration_cas_lost", "stale revision", reason=cas_reason
    )
    ctx = SimpleNamespace(
        store=store,
        actor=_worker_actor(),
        mutation_fence=None,
        registration_generation=_GEN,
    )
    env = SimpleNamespace(
        runtime_id=_RUNTIME,
        payload=_iso.ValidateAndRenewRegistrationRequestPayload(
            action="renew",
            machine_name=_MACHINE,
            expected_registration_gen=_GEN,
            expected_revision=_k.Revision(4),
        ),
    )
    res = _worker._handle_registration(ctx, env, _budget())
    assert res.effect_status is _k.EffectStatus.PROVEN_NO_EFFECT
    assert res.reason == cas_reason
    assert res.payload.eligible is False
    store.validate_and_renew_registration.assert_called_once()
    sent_req = store.validate_and_renew_registration.call_args.args[0]
    assert sent_req.expected_revision == _k.ExpectedRevision(_k.Revision(4))
