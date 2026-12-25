"""Regression tests for Wave 11 Card C4 (ObservationIndex pre-scan gather snapshot)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.scope_fence import PendingTxIntent
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.observation import index as _obs_index

_UTC = datetime(2026, 12, 25, 2, 30, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r11-c4")
_SUB_BYTES_96K = 96 * 1024
_PARENT_BYTES = 262_144


def _actor() -> kernel.VerifiedActor:
    principal = kernel.PrincipalKind.LIVE_AGENT
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=kernel.MachineName("m1"),
        capabilities=kernel.effective_capabilities(principal),
        runtime_id=kernel.RuntimeId("b" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _budget(*, ops: int = 256, sub_bytes: int = _SUB_BYTES_96K) -> kernel.WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=64,
            operations_limit=ops,
            bytes_limit=_PARENT_BYTES,
            soft_deadline_ms=5000,
        ),
        clock_ns=_clock,
    )
    return parent.sub_budget(
        items_limit=64,
        operations_limit=ops,
        bytes_limit=sub_bytes,
        soft_deadline_ms=5000,
    )


def _init_obs(tmp_path: Path, name: str) -> tuple[project.ProjectStore, _obs_index.ObservationIndex]:
    store = project.ProjectStore(
        tmp_path / name,
        storage=storage.DurableStore(),
        require_class_a_for_multiwriter=False,
    )
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    obs = _obs_index.ObservationIndex(store.layout, project_id=_PROJECT_ID, project_store=store)
    return store, obs


def _gather_intent(tx_id: str, machine: str, min_source_rev: int) -> PendingTxIntent:
    return PendingTxIntent(
        tx_id=kernel.TxId(tx_id),
        entity_kind="gather",
        subject_kind=None,
        subject_id=machine,
        min_source_rev=min_source_rev,
        expected_graph_rev=None,
        op_kind="gather",
        permanent_delete=False,
        registered_at="2026-12-25T02:30:00Z",
    )


def _seed_pending_gather_fence(
    store: project.ProjectStore,
    hx: str,
    intent: PendingTxIntent,
) -> project.ScopeFenceSnapshot:
    scope = kernel.ScopeKey(f"obs:{hx}")
    sf = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=store._storage, locks=store._locks)
    touch = project.ScopeTouch(
        scope_key=scope,
        entity_kind=intent.entity_kind,
        subject_kind=intent.subject_kind,
        subject_id=intent.subject_id,
        min_source_rev=intent.min_source_rev,
        expected_graph_rev=intent.expected_graph_rev,
        op_kind=intent.op_kind,
        permanent_delete=intent.permanent_delete,
    )
    with store._locks.shared(store._locks.schema_key(), create=False):
        with store._locks.exclusive(store._locks.scope_key(scope), create=True):
            return sf.mark_pending_pre_write(touch, tx_id=intent.tx_id, actor=_actor(), updated_at=_UTC)


def _capture_task_id_in_shard(hx: str) -> kernel.TaskId:
    seed = 1
    while True:
        tid = kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))
        seed += 1
        if _obs_index.observation_shard_hex(tid) == hx:
            return tid


def test_r11_c4_gather_committed_after_scan_not_cleared_by_rebuild_shard_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, obs = _init_obs(tmp_path, "proj-r11-step-post")
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    intent = _gather_intent("tx-gather-post-1", "m-post", min_source_rev=5)
    _seed_pending_gather_fence(store, hx, intent)

    # Seed one floor to verify View '5' floors stay active when gather intent is NOT cleared.
    tid = _capture_task_id_in_shard(hx)
    existing_floor = _cov.DeletionFloor(rev=(3,), tombstone_bit=1)
    monkeypatch.setattr(
        obs,
        "_read_existing_floors_for_rebuild",
        lambda hx_, fence_: {tid.value: existing_floor},
    )

    # Pre-scan gather slot is rev 4 (< min_source_rev 5).
    live_rev: list[int | None] = [4]
    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: SimpleNamespace(
            rev=None if live_rev[0] is None else kernel.Revision(live_rev[0])
        ),
    )

    orig_scan_tasks = obs._step_scan_tasks
    pre_file_checked: list[bool] = []

    def _scan_then_commit_gather(
        shard_hx: str,
        scope_key: kernel.ScopeKey,
        cur: _obs_index.ObservationRebuildCursor,
        cow: Any,
        publisher: Any,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
    ) -> Any:
        out = orig_scan_tasks(shard_hx, scope_key, cur, cow, publisher, actor=actor, budget=budget)
        gen = cur.candidate_state.candidate_gen
        pre_path = cow._base_dir / _obs_index._pre_gather_revs_rel(gen)
        assert pre_path.exists()
        assert len(storage.canonical_json_bytes(cur.to_dict())) < 2048
        pre_file_checked.append(True)
        # Coalesced gather commits AFTER scan finished reading tasks.
        live_rev[0] = 5
        return out

    monkeypatch.setattr(obs, "_step_scan_tasks", _scan_then_commit_gather)

    cur: _obs_index.ObservationRebuildCursor | None = None
    while True:
        res = obs.rebuild_shard_step(hx, actor=_actor(), budget=_budget(), cursor=cur, updated_at=_UTC)
        if res.status == "completed":
            assert res.rebuild_result is not None
            assert pre_file_checked == [True]
            after_fence = obs._reader.read_scope_fence(scope, ensure_durable=True)
            assert after_fence is not None
            assert after_fence.covered_rev < after_fence.rev.value + 1
            assert intent.tx_id.value in after_fence.pending
            # View '5' floor must remain preserved.
            cow = obs.cow_store_for_shard(hx)
            assert after_fence.view_root is not None
            manifest = cow.read_manifest(after_fence.view_root, expected_digest=after_fence.view_root_digest)
            refs_by_view = _obs_index._partition_refs_by_view(cow.iter_manifest_page_refs(manifest))
            assert len(refs_by_view["5"]) == 1
            break
        assert res.status == "incomplete"
        cur = res.cursor


def test_r11_c4_gather_committed_after_scan_not_cleared_by_sync_rebuild_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, obs = _init_obs(tmp_path, "proj-r11-sync-post")
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    intent = _gather_intent("tx-gather-sync-post-1", "m-sync-post", min_source_rev=5)
    _seed_pending_gather_fence(store, hx, intent)

    tid = _capture_task_id_in_shard(hx)
    existing_floor = _cov.DeletionFloor(rev=(3,), tombstone_bit=1)
    monkeypatch.setattr(
        obs,
        "_read_existing_floors_for_rebuild",
        lambda hx_, fence_: {tid.value: existing_floor},
    )

    live_rev: list[int | None] = [4]
    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: SimpleNamespace(
            rev=None if live_rev[0] is None else kernel.Revision(live_rev[0])
        ),
    )

    orig_collect = obs._collect_authoritative_shard_state

    def _collect_then_commit_gather(shard_hx: str) -> Any:
        out = orig_collect(shard_hx)
        # Coalesced gather commits AFTER scan finished reading tasks.
        live_rev[0] = 5
        return out

    monkeypatch.setattr(obs, "_collect_authoritative_shard_state", _collect_then_commit_gather)

    obs.rebuild_shard(hx, actor=_actor(), updated_at=_UTC)
    after_fence = obs._reader.read_scope_fence(scope, ensure_durable=True)
    assert after_fence is not None
    assert intent.tx_id.value in after_fence.pending
    cow = obs.cow_store_for_shard(hx)
    assert after_fence.view_root is not None
    manifest = cow.read_manifest(after_fence.view_root, expected_digest=after_fence.view_root_digest)
    refs_by_view = _obs_index._partition_refs_by_view(cow.iter_manifest_page_refs(manifest))
    assert len(refs_by_view["5"]) == 1


def test_r11_c4_gather_committed_before_scan_cleared_by_both_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Resumable rebuild_shard_step
    store1, obs1 = _init_obs(tmp_path, "proj-r11-step-pre")
    hx = "00"
    intent1 = _gather_intent("tx-gather-pre-step", "m-pre-step", min_source_rev=5)
    _seed_pending_gather_fence(store1, hx, intent1)
    monkeypatch.setattr(
        obs1._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(5)),
    )

    cur: _obs_index.ObservationRebuildCursor | None = None
    while True:
        res = obs1.rebuild_shard_step(hx, actor=_actor(), budget=_budget(), cursor=cur, updated_at=_UTC)
        if res.status == "completed":
            assert res.rebuild_result is not None
            after1 = obs1._reader.read_scope_fence(kernel.ScopeKey(f"obs:{hx}"), ensure_durable=True)
            assert after1 is not None
            assert intent1.tx_id.value not in after1.pending
            assert after1.pending_empty
            break
        assert res.status == "incomplete"
        cur = res.cursor

    # 2. Sync rebuild_shard
    store2, obs2 = _init_obs(tmp_path, "proj-r11-sync-pre")
    intent2 = _gather_intent("tx-gather-pre-sync", "m-pre-sync", min_source_rev=5)
    _seed_pending_gather_fence(store2, hx, intent2)
    monkeypatch.setattr(
        obs2._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(6)),
    )
    obs2.rebuild_shard(hx, actor=_actor(), updated_at=_UTC)
    after2 = obs2._reader.read_scope_fence(kernel.ScopeKey(f"obs:{hx}"), ensure_durable=True)
    assert after2 is not None
    assert intent2.tx_id.value not in after2.pending
    assert after2.pending_empty


def test_r11_c4_unborn_gather_cleared_and_busy_lock_returns_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, obs = _init_obs(tmp_path, "proj-r11-unborn")
    intent = _gather_intent("tx-gather-unborn", "m-unborn", min_source_rev=5)

    # Strictly unborn: rev=None
    monkeypatch.setattr(obs._reader, "read_gather_slot", lambda m, ensure_durable=True: SimpleNamespace(rev=None))
    assert obs._gather_intent_clearable(intent, pre_scan_rev=None) is True

    # Strictly unborn: rev=4 < min_source_rev=5
    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda m, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(4)),
    )
    assert obs._gather_intent_clearable(intent, pre_scan_rev=4) is True

    # Committed after scan began (pre_scan_rev=None, live rev=5 >= min_source_rev=5) -> False
    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda m, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(5)),
    )
    assert obs._gather_intent_clearable(intent, pre_scan_rev=None) is False
    assert obs._gather_intent_clearable(intent, pre_scan_rev=4) is False

    # Committed before scan began (pre_scan_rev=5 >= min_source_rev=5) -> True without lock
    assert obs._gather_intent_clearable(intent, pre_scan_rev=5) is True

    # Busy GATHER(60, EX) lock -> False without blocking
    @contextmanager
    def _busy_exclusive(*args: Any, **kwargs: Any):
        assert kwargs.get("blocking") is False
        yield SimpleNamespace(acquired=False)

    monkeypatch.setattr(obs._locks, "exclusive", _busy_exclusive)
    assert obs._gather_intent_clearable(intent, pre_scan_rev=None) is False


def test_r11_c4_no_pre_gather_file_when_no_gather_intents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, obs = _init_obs(tmp_path, "proj-r11-no-gather")
    hx = "00"
    sub_intent = PendingTxIntent(
        tx_id=kernel.TxId("tx-sub-only-1"),
        entity_kind="submission",
        subject_kind=None,
        subject_id="op-sub-only-1",
        min_source_rev=1,
        expected_graph_rev=None,
        op_kind="submit",
        permanent_delete=False,
        registered_at="2026-12-25T02:30:00Z",
    )
    _seed_pending_gather_fence(store, hx, sub_intent)
    gather_calls = 0

    def _forbid_gather(machine: Any, ensure_durable: bool = True) -> Any:
        nonlocal gather_calls
        gather_calls += 1
        return SimpleNamespace(rev=None)

    monkeypatch.setattr(obs._reader, "read_gather_slot", _forbid_gather)
    monkeypatch.setattr(obs._reader, "read_submission_manifest", lambda op, ensure_durable=True: None)
    res = obs.rebuild_shard_step(hx, actor=_actor(), budget=_budget(), updated_at=_UTC)
    assert res.status in ("incomplete", "completed")
    assert gather_calls == 0
    candidates_dir = obs.cow_store_for_shard(hx)._base_dir / "candidates"
    assert list(candidates_dir.rglob("pre_gather_revs.json")) == []


def test_r11_c4_pre_gather_write_budget_exhausted_reclaims_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, obs = _init_obs(tmp_path, "proj-r11-pre-budget")
    hx = "00"
    intent = _gather_intent("tx-gather-budget-1", "m-budget", min_source_rev=5)
    _seed_pending_gather_fence(store, hx, intent)
    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(4)),
    )
    orig_write_spill = _obs_index._write_spill_json

    def _fail_pre_gather(cow: Any, rel: str, payload: Any, **kwargs: Any) -> int:
        if rel.endswith("pre_gather_revs.json"):
            # Materialize the candidate directory so reclaim_candidate proves real cleanup.
            partial = cow._base_dir / rel
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text("{}", encoding="utf-8")
            raise _cov.ProjectionUnavailableError(
                "budget_exhausted",
                "injected pre_gather_revs exhaustion",
                reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
            )
        return orig_write_spill(cow, rel, payload, **kwargs)

    monkeypatch.setattr(_obs_index, "_write_spill_json", _fail_pre_gather)
    res = obs.rebuild_shard_step(hx, actor=_actor(), budget=_budget(), updated_at=_UTC)
    assert res.status == "incomplete"
    assert res.cursor is None
    assert res.candidate_reclaimed is True
    candidates_dir = obs.cow_store_for_shard(hx)._base_dir / "candidates"
    assert list(candidates_dir.rglob("pre_gather_revs.json")) == []


def test_r11_c4_legacy_candidate_without_pre_gather_file_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, obs = _init_obs(tmp_path, "proj-r11-legacy")
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    intent = _gather_intent("tx-gather-legacy-1", "m-legacy", min_source_rev=5)
    _seed_pending_gather_fence(store, hx, intent)

    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(4)),
    )
    orig_scan_tasks = obs._step_scan_tasks
    removed = False

    def _drop_pre_gather_and_commit(
        shard_hx: str,
        scope_key: kernel.ScopeKey,
        cur: _obs_index.ObservationRebuildCursor,
        cow: Any,
        publisher: Any,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
    ) -> Any:
        nonlocal removed
        out = orig_scan_tasks(shard_hx, scope_key, cur, cow, publisher, actor=actor, budget=budget)
        pre_path = cow._base_dir / _obs_index._pre_gather_revs_rel(cur.candidate_state.candidate_gen)
        assert pre_path.exists()
        pre_path.unlink()
        removed = True
        return out

    monkeypatch.setattr(obs, "_step_scan_tasks", _drop_pre_gather_and_commit)
    # Live slot is now >= min_source_rev, and pre_gather_revs.json is absent -> must NOT clear.
    orig_read_slot = obs._reader.read_gather_slot
    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: (
            SimpleNamespace(rev=kernel.Revision(5))
            if removed
            else orig_read_slot(machine, ensure_durable=ensure_durable)
        ),
    )

    cur: _obs_index.ObservationRebuildCursor | None = None
    while True:
        res = obs.rebuild_shard_step(hx, actor=_actor(), budget=_budget(), cursor=cur, updated_at=_UTC)
        if res.status == "completed":
            assert removed is True
            after_fence = obs._reader.read_scope_fence(scope, ensure_durable=True)
            assert after_fence is not None
            assert intent.tx_id.value in after_fence.pending
            assert after_fence.covered_rev < after_fence.rev.value + 1
            break
        assert res.status == "incomplete"
        cur = res.cursor
