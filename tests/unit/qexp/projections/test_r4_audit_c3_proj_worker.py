"""Unit regression tests for Wave-4 Track R4-C3 (P0-1, P0-2, P0-3, P1-1, P1-2, P1-3, P1-4)."""

from __future__ import annotations

import dataclasses
import os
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
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.observation import index as _obs_idx
from qqtools.plugins.qexp.projections.ready import selector as _selector
from qqtools.plugins.qexp.projections.runner import audit as _audit
from qqtools.plugins.qexp.projections.runner import handlers_lifecycle as _lc

_NOW = datetime(2026, 12, 24, 20, 0, 0, tzinfo=timezone.utc)
_ZERO_DIGEST = _k.Digest("0" * 64)


def _budget(*, items: int = 16, ops: int = 16, bytes_limit: int = 16 * 1024 * 1024) -> _k.WorkBudget:
    return _k.WorkBudget(
        _k.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=bytes_limit,
            soft_deadline_ms=10_000,
            initial_batch_size=min(4, items),
        ),
        clock_ns=time.monotonic_ns,
    )


def _worker_actor() -> _k.VerifiedActor:
    return _k.VerifiedActor(
        principal=_k.PrincipalKind.WORKER,
        delegator=_k.PrincipalKind.LIVE_AGENT,
        machine_name=_k.MachineName("m1"),
        capabilities=_k.PrincipalCapabilities.ADVANCE_OBLIGATION | _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
    )


def _build_cow_candidate(
    tmp_path: Path,
    *,
    num_pages: int,
    incarnation: str = "inc-1",
    target_rev: int = 1,
) -> tuple[_cow.CowPageStore, _cow.CowCandidateBuilder, _cow.CowCandidateState]:
    durable = _s.DurableStore()
    pid = _k.ProjectId("proj-r4c3")
    scope = _k.ScopeKey("obs:00")
    store = _cow.CowPageStore(
        tmp_path / "obs00", project_id=pid, domain="observation", scope_key=scope, storage=durable
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation=incarnation,
        target_rev=target_rev,
        source_evidence_digest=_k.Digest("a" * 64),
        source_scope_rev=1,
        candidate_gen="cand-r4c3",
    )
    for i in range(num_pages):
        key = (f"k{i:05d}",)
        step = builder.append_page(
            state,
            entries=[{"k": key[0], "v": i}],
            min_key=key,
            max_key=key,
            budget=_budget(items=100, ops=100),
        )
        assert step.committed
        state = step.state
    return store, builder, state


# ---------------------------------------------------------------------------
# P0-1(a): 16-op minimum CoW checkpoint replay stall
# ---------------------------------------------------------------------------


def test_p0_1a_cow_checkpoint_replay_advances_at_16_op_minimum(tmp_path: Path) -> None:
    _store, builder, state = _build_cow_candidate(tmp_path, num_pages=40)

    # Initial checkpoint with 1 preceding evidence op and 16-op budget.
    b1 = _budget(items=16, ops=16)
    res = b1.reserve(max_operations=1)
    assert res is not None
    res.commit(actual_operations=1)
    step1 = builder.finalize_manifest(state, budget=b1, checkpoint_refs=10)
    assert not step1.committed
    assert step1.state.pages_checkpointed > 0
    ckpt1 = step1.state

    # Advance once and simulate losing the updated cursor while retaining written artifacts.
    b2 = _budget(items=16, ops=16)
    res2 = b2.reserve(max_operations=1)
    assert res2 is not None
    res2.commit(actual_operations=1)
    step2 = builder.finalize_manifest(ckpt1, budget=b2, checkpoint_refs=10)
    assert not step2.committed
    assert step2.state.pages_checkpointed > ckpt1.pages_checkpointed

    # Replay from ckpt1 with 16 ops and 1 preceding op: must advance strictly past ckpt1.pages_checkpointed!
    b3 = _budget(items=16, ops=16)
    res3 = b3.reserve(max_operations=1)
    assert res3 is not None
    res3.commit(actual_operations=1)
    step3 = builder.finalize_manifest(ckpt1, budget=b3, checkpoint_refs=10)
    assert step3.state.pages_checkpointed > ckpt1.pages_checkpointed


# ---------------------------------------------------------------------------
# P0-1(b): Large-to-small replay (32-ref dir_node restarted under 16-op budget)
# ---------------------------------------------------------------------------


def test_p0_1b_cow_large_to_small_replay_converges_under_16_ops(tmp_path: Path) -> None:
    store, builder, state = _build_cow_candidate(tmp_path, num_pages=32)

    # Write a 32-ref dir_node directly (simulating a large-budget run crashing before writing dir_index).
    page_refs = []
    for i in range(32):
        rel = _cow.candidate_page_rel(state.candidate_gen, i, state.target_rev)
        env, _ = store.read_page_measured(rel, budget=None)
        page_refs.append(
            _cow.CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
        )
    dir_rel = _cow.candidate_dir_node_rel(state.candidate_gen, 0, state.target_rev)
    store.write_dir_node(
        incarnation=state.incarnation,
        dir_rev=state.target_rev,
        dir_index=0,
        page_refs=page_refs,
        rel_path=dir_rel,
        budget=None,
    )

    # Restart from pages_checkpointed=0 with a 16-op budget: must verify incrementally and commit.
    cur = state
    v_rel = builder._dir_verify_rel(cur.candidate_gen, 0)
    for _ in range(12):
        step = builder.finalize_manifest(cur, budget=_budget(items=16, ops=16), checkpoint_refs=10)
        cur = step.state
        if step.committed:
            break
    assert cur.is_finalized
    assert cur.pages_checkpointed == 32
    assert not (store._base_dir / v_rel).exists()


# ---------------------------------------------------------------------------
# P0-2: Observation rebuild spill cursor advances mid-task under 16 ops
# ---------------------------------------------------------------------------


def _make_evidence(scope: _k.ScopeKey, *, rev: int = 1) -> _obs_idx.ScopeEvidence:
    return _obs_idx.ScopeEvidence(
        scope_key=scope,
        exists=True,
        scope_incarnation=_k.Incarnation("inc-1"),
        cell_incarnation=_k.Incarnation("inc-1"),
        rev=rev,
        covered_rev=0,
        view_root=None,
        view_root_digest=None,
        domain_meta_digest=_ZERO_DIGEST,
        pending_count=0,
        pending_digest=_ZERO_DIGEST,
    )


def _valid_task_id(idx: int) -> _k.TaskId:
    alphabet = "23456789abcdefghjkmnpqrstvwxyz"
    chars = []
    n = idx
    for _ in range(12):
        chars.append(alphabet[n % len(alphabet)])
        n //= len(alphabet)
    return _k.TaskId("".join(reversed(chars)))


def test_p0_2_observation_spill_cursor_round_trip_and_mid_task_resume(tmp_path: Path) -> None:
    # Verify ObservationRebuildCursor validates and round-trips spill_view_idx.
    scope = _k.ScopeKey("obs:00")
    evidence = _make_evidence(scope, rev=1)
    cand = _cow.CowCandidateState(
        candidate_gen="c" + "0" * 15,
        incarnation="inc-1",
        target_rev=2,
        pages_written=0,
        entries_written=0,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        page_refs_chain_digest=_ZERO_DIGEST,
    )
    stamp = _s.DirectoryStamp(dev=1, ino=2, ctime_ns=3)
    cur = _obs_idx.ObservationRebuildCursor(
        shard_hex="00",
        phase="scan_tasks",
        view_index=0,
        emit_page_idx=0,
        tasks_dir_stamp=stamp,
        tasks_dir_cookie=0,
        tomb_dir_stamp=None,
        tomb_dir_cookie=None,
        run_heads={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        run_tails={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        merge_active=False,
        merge_left_page=0,
        merge_left_idx=0,
        merge_right_page=0,
        merge_right_idx=0,
        merge_out_page=0,
        obs_pages_written=0,
        plan_obs_page_idx=0,
        candidate_state=cand,
        source_evidence=evidence,
        covered_rev=1,
        entry_count=0,
        phase_counts={},
        paused_queued_count=0,
        view_counts={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        expected_view_counts={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        clear_tx_count=0,
        clear_tx_pages=0,
        spill_view_idx=4,
        spill_scan_limit=1,
    )
    restored = _obs_idx.ObservationRebuildCursor.from_dict(cur.to_dict())
    assert restored.spill_view_idx == 4
    assert restored.spill_scan_limit == 1

    # spill_view_idx > 0 with spill_scan_limit == 0 must be rejected.
    with pytest.raises(_k.ValidationError, match="spill_scan_limit"):
        dataclasses.replace(cur, spill_view_idx=1, spill_scan_limit=0)

    # Phase other than scan_tasks rejects non-zero spill_view_idx.
    with pytest.raises(_k.ValidationError, match="spill_view_idx"):
        dataclasses.replace(cur, phase="scan_tombstones", spill_view_idx=1)


def test_p0_2_step_scan_tasks_resumes_4_view_grouped_task_cross_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _p.ProjectStore(tmp_path, storage=_s.DurableStore())
    store.layout.tasks_dir.mkdir(parents=True, exist_ok=True)

    # Pick a valid 12-char TaskId that hashes to shard "00".
    tid = None
    for i in range(10_000):
        cand_id = _valid_task_id(i)
        if _obs_idx.observation_shard_hex(cand_id) == "00":
            tid = cand_id
            break
    assert tid is not None
    (store.layout.tasks_dir / tid.value).mkdir()

    obs_index = _obs_idx.ObservationIndex(
        store.layout,
        reader=store.reader,
        storage=store._storage,
        locks=store.locks,
        project_store=store,
    )
    obs_index._project_id = _k.ProjectId("proj-r4c3")
    cow = obs_index.cow_store_for_shard("00")
    builder = _cow.CowCandidateBuilder(cow)
    evidence = _make_evidence(_k.ScopeKey("obs:00"), rev=1)
    cand = builder.begin(
        incarnation="inc-1",
        target_rev=2,
        source_evidence_digest=evidence.digest(),
        source_scope_rev=evidence.rev,
        candidate_gen="cand-p02-obs",
    )
    cur = _obs_idx.ObservationRebuildCursor(
        shard_hex="00",
        phase="scan_tasks",
        view_index=0,
        emit_page_idx=0,
        tasks_dir_stamp=None,
        tasks_dir_cookie=None,
        tomb_dir_stamp=None,
        tomb_dir_cookie=None,
        run_heads={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        run_tails={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        merge_active=False,
        merge_left_page=0,
        merge_left_idx=0,
        merge_right_page=0,
        merge_right_idx=0,
        merge_out_page=0,
        obs_pages_written=0,
        plan_obs_page_idx=0,
        candidate_state=cand,
        source_evidence=evidence,
        covered_rev=1,
        entry_count=0,
        phase_counts={},
        paused_queued_count=0,
        view_counts={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        expected_view_counts={t: 0 for t in _obs_idx.OBSERVATION_VIEW_TAGS},
        clear_tx_count=0,
        clear_tx_pages=0,
    )

    fake_row = {
        "task_id": tid.value,
        "name": "grouped-job",
        "group_name": "grp-a",
        "phase": "queued",
        "paused": False,
        "phase_changed_at": "2026-12-24T20:00:00+00:00",
        "source_task_rev": 1,
        "priority": 0,
    }
    monkeypatch.setattr(
        _obs_idx.ObservationRow, "from_task_aggregate", lambda _agg: SimpleNamespace(to_dict=lambda: fake_row)
    )
    monkeypatch.setattr(
        _obs_idx.GroupMemberRow,
        "from_observation_dict",
        lambda row: SimpleNamespace(
            to_dict=lambda: {
                "group_name": row["group_name"],
                "task_id": row["task_id"],
                "phase": row["phase"],
                "paused": row["paused"],
                "name": row["name"],
                "source_task_rev": row["source_task_rev"],
            }
        ),
    )
    monkeypatch.setattr(
        _obs_idx.ActiveIndexRow,
        "from_observation_dict",
        lambda row: SimpleNamespace(
            to_dict=lambda: {
                "bucket": "queued",
                "task_id": row["task_id"],
                "phase": row["phase"],
                "paused": row["paused"],
                "name": row["name"],
                "group_name": row["group_name"],
                "source_task_rev": row["source_task_rev"],
            }
        ),
    )
    monkeypatch.setattr(obs_index, "_charge_read_tombstone", lambda _tid, b: (None, _consume_one(b)))
    monkeypatch.setattr(obs_index, "_charge_read_task", lambda _tid, b: (object(), _consume_one(b)))

    # Slice 1 uses ops=9 (scan_limit=1), exhausting mid-task after 3 views;
    # Slice 2 uses a larger ops=64 budget — spill_scan_limit MUST preserve scan_limit=1!
    cur1, early1 = obs_index._step_scan_tasks(
        "00",
        _k.ScopeKey("obs:00"),
        cur,
        cow,
        publisher=SimpleNamespace(),
        actor=_worker_actor(),
        budget=_budget(items=16, ops=9),
    )
    assert early1 is not None
    assert cur1.spill_view_idx > 0
    assert cur1.spill_view_idx < 6
    assert cur1.spill_scan_limit == 1
    round_tripped = _obs_idx.ObservationRebuildCursor.from_dict(cur1.to_dict())
    assert round_tripped.spill_scan_limit == 1

    # Slice 2 with larger ops=64 budget finishes the remaining view(s) and resets spill_scan_limit!
    cur2, early2 = obs_index._step_scan_tasks(
        "00",
        _k.ScopeKey("obs:00"),
        round_tripped,
        cow,
        publisher=SimpleNamespace(),
        actor=_worker_actor(),
        budget=_budget(items=64, ops=64),
    )
    assert early2 is None
    assert cur2.phase == "merge_views"
    assert cur2.spill_view_idx == 0
    assert cur2.spill_scan_limit == 0
    assert cur2.entry_count == 1
    assert cur2.expected_view_counts["0"] == 1
    assert cur2.expected_view_counts["1"] == 1
    assert cur2.expected_view_counts["3"] == 1
    assert cur2.expected_view_counts["4"] == 1


def _consume_one(b: _k.WorkBudget) -> bool:
    r = b.reserve(max_operations=1)
    if r is None:
        return False
    r.commit(actual_operations=1)
    return True


# ---------------------------------------------------------------------------
# P0-3: rb_pending allows admin repair --max-work-items 1 to skip repeat probe
# ---------------------------------------------------------------------------


def test_p0_3_rb_pending_validation_in_audit_phase_state() -> None:
    assert _audit._is_valid_rb_pending_meta({"kind": "obs", "target": "00"}, expected_kind="obs", expected_target="00")
    assert not _audit._is_valid_rb_pending_meta(
        {"kind": "obs", "target": "01"}, expected_kind="obs", expected_target="00"
    )
    assert not _audit._is_valid_rb_pending_meta(
        {"kind": "obs", "target": "00", "extra": 1}, expected_kind="obs", expected_target="00"
    )


def test_p0_3_phase_projections_skips_repeat_probe_on_1_item_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout = _p.ProjectLayout(tmp_path)
    (layout.ready_indexes_dir / "owners").mkdir(parents=True, exist_ok=True)
    layout.scheduling_scopes_dir.mkdir(parents=True, exist_ok=True)
    owners_stamp = {"dev": 1, "ino": 1, "ctime_ns": 1}
    scopes_stamp = {"dev": 1, "ino": 2, "ctime_ns": 2}
    data: dict[str, Any] = {
        "inner_key": "obs",
        "inner_meta": {"idx": 0},
        "pending_keys": [],
        "dir_stamps": {
            "indexes/ready/owners": owners_stamp,
            "scheduling/scopes": scopes_stamp,
        },
        "counts": {"crit": 0, "err": 0, "miss_lock": 0, "corrupt": 0, "unver": 0, "omitted": 0},
    }

    probe_calls = 0
    rebuild_calls = 0

    class _FakeObsIndex:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def check_health_readonly(self, _hx: str) -> Any:
            nonlocal probe_calls
            probe_calls += 1
            return (SimpleNamespace(healthy=False, status=SimpleNamespace(value="unverified"), reason=None), None)

        def rebuild_shard_step(
            self, _hx: str, *, actor: Any, budget: _k.WorkBudget, cursor: Any, updated_at: Any
        ) -> Any:
            nonlocal rebuild_calls
            rebuild_calls += 1
            res = budget.reserve(max_operations=1)
            if res is None:
                return SimpleNamespace(
                    status="budget_exhausted",
                    cursor=None,
                    exhausted_reason=_k.ExhaustionReason.ITEMS,
                )
            res.commit(actual_operations=1)
            budget.consume_item()
            return SimpleNamespace(status="completed", cursor=None, exhausted_reason=None)

    monkeypatch.setattr(_audit._obs, "ObservationIndex", _FakeObsIndex)

    def _make_env(budget: _k.WorkBudget) -> _audit._PhaseEnv:
        opts = _audit._AuditRunOptions(
            retry_intervention=False,
            repair_projections=True,
            actor=_worker_actor(),
            now_utc=_NOW,
            ctx=SimpleNamespace(mutation_fence=None, store=None),
        )
        return _audit._PhaseEnv(
            state=_audit._AuditState(data),
            layout=layout,
            project_id=_k.ProjectId("proj-r4c3"),
            reader=SimpleNamespace(read_scope_fence=lambda *_a, **_kw: None),
            durable=_s.DurableStore(),
            locks=SimpleNamespace(hierarchy=None),
            budget=budget,
            options=opts,
        )

    # Slice 1: health probe consumes the 1 item; rebuild returns cursor=None -> rb_pending saved!
    done1 = _audit._phase_projections(_make_env(_budget(items=1, ops=32)))
    assert done1 is False
    assert probe_calls == 1
    assert rebuild_calls == 1
    assert data["inner_meta"].get("rb_pending") == {"kind": "obs", "target": "00"}

    # Slice 2: skips redundant health probe and runs rebuild_shard_step directly to completion!
    # Stop after shard 00 by using a 1-item budget again.
    done2 = _audit._phase_projections(_make_env(_budget(items=1, ops=32)))
    assert done2 is False
    assert probe_calls == 1  # NOT incremented!
    assert rebuild_calls == 2
    assert "rb_pending" not in data["inner_meta"]


# ---------------------------------------------------------------------------
# P1-1 & P1-2: Peer Gather missing registration & superseded generation
# ---------------------------------------------------------------------------


def test_p1_1_build_machine_view_missing_peer_registration_uses_none() -> None:
    snap = {
        "usable_gpu_count": 2,
        "free_gpu_count": 2,
        "free_cpu_count": 4,
        "drain_active": False,
        "visible_gpu_ids": [0, 1],
        "draining_gpu_ids": [],
        "reserved_gpu_ids": [],
        "external_busy_gpu_ids": [],
    }
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("m1"),
        registration_generation=_k.Incarnation("inc-local"),
        store=SimpleNamespace(
            reader=SimpleNamespace(
                read_machine_state=lambda _m, _kind: snap,
                read_machine_registration=lambda _m, ensure_durable=False: None,
            )
        ),
    )
    view = _worker._build_machine_view_for_machine(ctx, _k.MachineName("m2"))
    assert view is not None
    assert view.snapshot_generation is None


def test_p1_2_discover_gather_maintenance_detects_superseded_registration() -> None:
    tid = _valid_task_id(42)
    slot = SimpleNamespace(
        phase="ACTIVE",
        active_target=SimpleNamespace(task_id=tid),
        registration_generation=_k.Incarnation("gen-old"),
    )
    reg = SimpleNamespace(
        status="eligible",
        registration_generation=_k.Incarnation("gen-new"),
    )
    ctx = SimpleNamespace(
        machine_name=_k.MachineName("m1"),
        store=SimpleNamespace(
            reader=SimpleNamespace(
                read_gather_slot=lambda _m, ensure_durable=False: slot,
                read_machine_registration=lambda _m, ensure_durable=False: reg,
            )
        ),
    )
    hit = _worker._discover_gather_maintenance_for_machine(ctx, _k.MachineName("m1"), None)
    assert hit == tid


# ---------------------------------------------------------------------------
# P1-3: Ready selector budget metering & quiescence early stop
# ---------------------------------------------------------------------------


def test_p1_3_selector_meters_budget_and_worker_passes_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    class _FakeEngine:
        def probe_quiescence(self, mv: Any, mode: str = "normal", **kw: Any) -> Any:
            seen.append({"op": "quiescence", "mode": mode, **kw})
            return SimpleNamespace(
                coverage=SimpleNamespace(state=SimpleNamespace(value="verified")),
                coverage_proof=None,
                has_primary_demand=False,
                quiescent=True,
                reason=None,
            )

        def probe_primary_demand(self, mv: Any, free_cap: int, lane: str, **kw: Any) -> Any:
            seen.append({"op": "primary_demand", "lane": lane, **kw})
            return SimpleNamespace(
                state=_k.PrimaryDemandState.NO_PRIMARY_DEMAND,
                coverage_proof=None,
                witness=None,
                reason=None,
            )

        def select_next(self, sctx: Any, mv: Any, continuation: Any = None, **kw: Any) -> Any:
            seen.append({"op": "select_next", **kw})
            return SimpleNamespace(
                outcome=_k.Exhausted(),
                coverage_proof=None,
                gather_decision=None,
            )

    monkeypatch.setattr(_worker, "_make_queue_engine", lambda _ctx: _FakeEngine())
    monkeypatch.setattr(
        _worker,
        "_build_machine_view",
        lambda _ctx: SimpleNamespace(unreserved_gpu_capacity=2, unreserved_cpu_capacity=4, group_gpu_usage={}),
    )
    monkeypatch.setattr(_worker, "_discover_gather_maintenance_task_id", lambda *_a: None)
    monkeypatch.setattr(_worker, "_read_outbox_revision_bounded", lambda _ctx: 1)

    ctx = SimpleNamespace(machine_name=_k.MachineName("m1"), registration_generation=_k.Incarnation("inc-1"))
    b = _budget(items=17, ops=43)

    env_q = SimpleNamespace(payload=_iso.ObserveScopeStateRequestPayload(scope_kind="quiescence"))
    _worker._handle_observe_scope(ctx, env_q, b)
    assert seen[-1]["op"] == "quiescence"
    assert seen[-1]["budget"] is b
    assert seen[-1]["max_task_hydrations"] == 17
    assert seen[-1]["max_page_reads"] == 43

    env_pd = SimpleNamespace(
        payload=_iso.ObserveScopeStateRequestPayload(scope_kind="primary_demand", scope_keys=("gpu",))
    )
    _worker._handle_observe_scope(ctx, env_pd, b)
    assert seen[-1]["op"] == "primary_demand"
    assert seen[-1]["budget"] is b
    assert seen[-1]["max_task_hydrations"] == 17
    assert seen[-1]["max_page_reads"] == 43

    env_c = SimpleNamespace(
        payload=_iso.ObserveCandidatesRequestPayload(
            round_id="r1",
            lane="gpu",
            admission_role="primary",
            max_candidates=64,
        )
    )
    _worker._handle_observe_candidates(ctx, env_c, b)
    assert seen[-1]["op"] == "select_next"
    assert seen[-1]["budget"] is b
    assert seen[-1]["max_task_hydrations"] == 17  # clamped by budget.policy.items_limit
    assert seen[-1]["max_page_reads"] == 43

    # Verify probe_quiescence(mode="normal") enables stop_on_runnable=True and forwards budget.
    engine = _selector.QueueEngine.__new__(_selector.QueueEngine)
    captured_opts: list[_selector._ScanOptions] = []

    def _fake_scan(_mv: Any, _lanes: Any, _usage: Any, _cont: Any, opts: _selector._ScanOptions) -> Any:
        captured_opts.append(opts)
        return SimpleNamespace(
            candidate=None,
            demand_task_id=None,
            gather_decision=None,
            gather_blocked=False,
            coverage_proof=None,
            coverage_envelope=SimpleNamespace(state=None, reason=None),
            scan_state=SimpleNamespace(
                waiting_task_ids=set(),
                pinned_prereq_entries={},
                continuation=lambda: None,
            ),
        )

    engine._scan_one = _fake_scan  # type: ignore[method-assign]
    mv = _k.MachineView(
        machine_name=_k.MachineName("m1"),
        visible_gpus=(0,),
        draining_gpus=(),
        reserved_gpus=(),
        external_busy_gpus=(),
        external_vram_policy=_k.ExternalVramPolicy.IGNORE,
        unreserved_gpu_capacity=1,
        unreserved_cpu_capacity=2,
        group_gpu_usage={},
        provisional_offer_deducted=False,
        provisional_offer_task_id=None,
        provisional_offer_gpus=0,
        capacity_known=True,
        group_usage_known=True,
        is_stale=False,
        snapshot_generation=_k.Incarnation("inc-1"),
        gpu_capacity_known=True,
    )
    engine.probe_quiescence(mv, mode="normal", budget=b)
    assert captured_opts[0].stop_on_runnable is True
    assert captured_opts[0].budget is b

    # Also verify real _hydrate_prereqs charges budget ops & items for prerequisite evidence reads.
    prereq_tid = _valid_task_id(101)
    monkeypatch.setattr(
        _selector._inspect,
        "prereq_evidence",
        lambda _pid, _reader: SimpleNamespace(status=_k.PrerequisiteStatus.SUCCEEDED),
    )
    obs_scope = _p.observation_shard_scope_key(prereq_tid)
    ss = _selector._ScanState(
        waiting_task_ids=set(),
        pinned_prereq_entries={},
        observed_prereq_entries={obs_scope: SimpleNamespace(incarnation="inc-1", rev=1)},
        limit_blocked_group_usage={},
    )
    engine._capture_obs_prereq_scopes = lambda *_a: True  # type: ignore[method-assign]
    engine._reader = None  # type: ignore[assignment]
    dep_budget = _budget(items=1, ops=1)
    gate, _ = engine._hydrate_prereqs(
        (0, 0, "t"),
        "b",
        1,
        "t",
        1,
        1,
        (prereq_tid,),
        ss,
        max_hydrations=10,
        budget=dep_budget,
    )
    assert gate is _k.DependencyGateState.READY
    dep_snap = dep_budget.snapshot()
    assert dep_snap.operations_consumed == 1
    assert dep_snap.items_consumed == 1

    # Verify Gather-style 1-item budget consumes target item before nested prereq hydration (no InvariantViolationError).
    b_one = _budget(items=1, ops=4)
    g_state = _selector._ScanState(
        waiting_task_ids=set(),
        pinned_prereq_entries={},
        observed_prereq_entries={obs_scope: SimpleNamespace(incarnation="inc-1", rev=1)},
        limit_blocked_group_usage={},
    )
    admitted_g, g_res = _selector._admit_hydration_budget(b_one, g_state)
    assert admitted_g is True
    _selector._finish_hydration_budget(b_one, g_res)
    gate_one, _ = engine._hydrate_prereqs(
        (0, 0, "g"),
        "gather.m1",
        0,
        "g",
        1,
        1,
        (prereq_tid,),
        g_state,
        max_hydrations=10,
        budget=b_one,
    )
    assert gate_one is None
    assert g_state.budget_hit is True
    assert g_state.pending_dep is not None
    assert b_one.snapshot().items_consumed == 1

    # Slice 2 (1-item resume): re-validating target charges 1 op with consume_item=False so the sole item
    # advances pending_dep past index 0 instead of stalling.
    b_two = _budget(items=1, ops=4)
    g_state2 = _selector._ScanState(
        waiting_task_ids=set(),
        pinned_prereq_entries={},
        observed_prereq_entries={obs_scope: SimpleNamespace(incarnation="inc-1", rev=1)},
        limit_blocked_group_usage={},
    )
    admitted_g2, g_res2 = _selector._admit_hydration_budget(b_two, g_state2)
    assert admitted_g2 is True
    _selector._finish_hydration_budget(b_two, g_res2, consume_item=False)
    gate_two, _ = engine._hydrate_prereqs(
        (0, 0, "g"),
        "gather.m1",
        0,
        "g",
        1,
        1,
        (prereq_tid,),
        g_state2,
        max_hydrations=10,
        prior_next_index=g_state.pending_dep.next_index,
        prior_gate_state=_k.DependencyGateState(g_state.pending_dep.gate_state),
        prior_obs_versions_digest=g_state.pending_dep.obs_versions_digest,
        budget=b_two,
    )
    assert gate_two is _k.DependencyGateState.READY
    assert b_two.snapshot().items_consumed == 1
    assert b_two.snapshot().operations_consumed == 2

    # Verify ReadyIndex._charge_cow_read charges 1 op per read and _load_owners catches BUDGET_EXHAUSTED cleanly.
    from qqtools.plugins.qexp.projections.ready import index as _ready_idx

    man_budget = _budget(items=4, ops=1)
    assert _ready_idx._charge_cow_read(man_budget, lambda: "ok") == "ok"
    assert man_budget.snapshot().operations_consumed == 1
    with pytest.raises(_cow.ProjectionUnavailableError) as exc_info:
        _ready_idx._charge_cow_read(man_budget, lambda: "never")
    assert exc_info.value.reason is not None
    assert exc_info.value.reason.code == _cow.ProjectionReasonCode.BUDGET_EXHAUSTED.value

    owner_scope = _k.ScopeKey("ready:machine.m1")
    engine._ready_index = SimpleNamespace(  # type: ignore[assignment]
        read_owner_manifest=lambda *_a, budget=None, **_kw: _ready_idx._charge_cow_read(budget, lambda: None)
    )
    owners, load_err = engine._load_owners(
        (owner_scope,),
        _k.MachineName("m1"),
        False,
        {owner_scope: SimpleNamespace(view_root="manifests/m1.json", view_root_digest=_ZERO_DIGEST)},
        budget=man_budget,
    )
    assert owners == []
    assert load_err is not None


def test_p1_4_gc_resuming_with_dir_progress_and_sidecar_validation(tmp_path: Path) -> None:
    # Verify _resume_verify_existing_dir_node rejects mismatched incarnation/target_rev/last_max_key sidecar.
    store, builder, state = _build_cow_candidate(tmp_path, num_pages=32)
    page_refs = []
    for i in range(32):
        rel = _cow.candidate_page_rel(state.candidate_gen, i, state.target_rev)
        env, _ = store.read_page_measured(rel, budget=None)
        page_refs.append(
            _cow.CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
        )
    dir_rel = _cow.candidate_dir_node_rel(state.candidate_gen, 0, state.target_rev)
    dir_ref = store.write_dir_node(
        incarnation=state.incarnation,
        dir_rev=state.target_rev,
        dir_index=0,
        page_refs=page_refs,
        rel_path=dir_rel,
        budget=None,
    )
    v_rel = builder._dir_verify_rel(state.candidate_gen, 0)
    builder._write_dir_verify_state(
        v_rel,
        {
            "incarnation": "wrong-inc",
            "target_rev": state.target_rev,
            "dir_index": 0,
            "dir_rel": dir_rel,
            "dir_digest": dir_ref.content_digest.value,
            "start": 0,
            "target_len": 32,
            "verified_count": 1,
            "page_refs_chain_digest": _ZERO_DIGEST.value,
            "page_count": 1,
            "entry_count": 1,
            "last_max_key": ["k00000"],
        },
        budget=None,
    )
    with pytest.raises(_cow.ProjectionUnavailableError):
        builder.finalize_manifest(state, budget=_budget(items=16, ops=16), checkpoint_refs=10)

    # Verify strict int check on sidecar fields rejects bool verified_count.
    with pytest.raises(_cow.ProjectionUnavailableError):
        builder._write_dir_verify_state(
            v_rel,
            {
                "incarnation": state.incarnation,
                "target_rev": state.target_rev,
                "dir_index": 0,
                "dir_rel": dir_rel,
                "dir_digest": dir_ref.content_digest.value,
                "start": 0,
                "target_len": 32,
                "verified_count": True,
                "page_refs_chain_digest": _ZERO_DIGEST.value,
                "page_count": 1,
                "entry_count": 1,
                "last_max_key": ["k00000"],
            },
            budget=None,
        )
        builder.finalize_manifest(state, budget=_budget(items=16, ops=16), checkpoint_refs=10)


# ---------------------------------------------------------------------------
# P1-4: Bounded sweep scan & budgeted resumable 2-level live-path collection
# ---------------------------------------------------------------------------


def test_p1_4_scan_sweep_dir_page_is_bounded_and_skips_symlinks(tmp_path: Path) -> None:
    d = tmp_path / "pages"
    d.mkdir()
    for i in range(60):
        (d / f"p{i:04d}.json").write_text("{}", encoding="utf-8")
    os.symlink(d / "p0000.json", d / "sym.json")

    seen: list[str] = []
    cookie: int | None = None
    pages = 0
    while True:
        names, next_ck, done = _lc._scan_sweep_dir_page(d, limit=16, after_name=cookie)
        assert len(names) <= 16
        assert "sym.json" not in names
        seen.extend(names)
        pages += 1
        if done:
            break
        cookie = next_ck
    assert pages >= 4
    assert len(set(seen)) == 60


def test_p1_4_collect_live_cow_paths_resumable_meters_dir_nodes(tmp_path: Path) -> None:
    store, builder, state = _build_cow_candidate(tmp_path, num_pages=4)
    # Finalize candidate to produce a real 2-level manifest with a CowDirNode.
    final = builder.finalize_manifest(state, budget=_budget(items=100, ops=100), checkpoint_refs=2)
    assert final.committed
    assert final.state.manifest_path is not None

    read_calls = 0
    orig_read_dir_node = store.read_dir_node

    def _counting_read_dir(rel: str, *, expected_digest: _k.Digest | None = None) -> Any:
        nonlocal read_calls
        read_calls += 1
        return orig_read_dir_node(rel, expected_digest=expected_digest)

    store.read_dir_node = _counting_read_dir  # type: ignore[method-assign]

    live: set[str] = set()
    cursor: dict[str, Any] = {}

    # 1-op budget: reads ONLY the manifest and yields exhausted=True WITHOUT reading any dir node!
    exhausted1 = _lc._collect_live_cow_paths_resumable(
        store,
        "observation",
        final.state.manifest_path,
        final.state.manifest_digest,
        budget=_budget(items=4, ops=1),
        live=live,
        state=cursor,
        idx_key="idx",
        ovf_key="ovf",
    )
    assert exhausted1 is True
    assert read_calls == 0

    # Subsequent 10-op budget completes collection across all dir nodes.
    exhausted2 = _lc._collect_live_cow_paths_resumable(
        store,
        "observation",
        final.state.manifest_path,
        final.state.manifest_digest,
        budget=_budget(items=10, ops=10),
        live=live,
        state=cursor,
        idx_key="idx",
        ovf_key="ovf",
    )
    assert exhausted2 is False
    assert read_calls == 1
    assert len([p for p in live if p.startswith("candidates/") and "/pages/" in p]) == 4
