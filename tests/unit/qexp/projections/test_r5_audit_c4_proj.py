"""Regression tests for Round-5 Track-2 projection findings (T2-P1-01, T2-P1-03, T2-P1-04, T2-P1-05)."""

from __future__ import annotations

import errno
import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage.cow_pages import candidate_dir_rel as _candidate_dir_rel
from qqtools.plugins.qexp.projections.dependencies import index as _dep_index
from qqtools.plugins.qexp.projections.ready import index as _ready_index
from qqtools.plugins.qexp.projections.ready import inspect as _inspect
from qqtools.plugins.qexp.projections.ready import selector as _selector
from qqtools.plugins.qexp.projections.runner import handlers_lifecycle as _lifecycle
from qqtools.plugins.qexp.projections.runner.contracts import RunnerContext, WorkBudget

_UTC = datetime(2026, 12, 24, 21, 0, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r5-c4")


def _actor(name: str = "m1") -> kernel.VerifiedActor:
    principal = kernel.PrincipalKind.LIVE_AGENT
    caps = kernel.effective_capabilities(principal)
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=kernel.MachineName(name),
        capabilities=caps,
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _runner_ctx(store: project.ProjectStore) -> RunnerContext:
    return RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=kernel.MachineName("m1"),
        store=store,
        reader=store.reader,
        now_utc=lambda: _UTC,
    )


def _mv(machine: str = "m1") -> kernel.MachineView:
    return kernel.MachineView(
        machine_name=kernel.MachineName(machine),
        visible_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=4,
        unreserved_cpu_capacity=8,
        capacity_known=True,
        group_usage_known=True,
    )


def _budget(
    *,
    items: int = 64,
    ops: int = 256,
    nbytes: int = 256 * 1024,
    soft_deadline_ms: int = 50,
) -> WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 10_000
        return ticks[0]

    return WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=nbytes,
            soft_deadline_ms=soft_deadline_ms,
            initial_batch_size=min(4, items),
        ),
        clock_ns=_clock,
    )


# ---------------------------------------------------------------------------
# T2-P1-05: Unreadable Ready directories must NOT mint false emptiness proofs
# ---------------------------------------------------------------------------


def test_t2_p1_05_safe_listdir_propagates_non_missing_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "does_not_exist"
    assert _inspect._safe_listdir(missing) == []

    real_dir = tmp_path / "unreadable"
    real_dir.mkdir()

    def _perm_err(_p: Any) -> list[str]:
        raise PermissionError(errno.EACCES, "permission denied")

    monkeypatch.setattr(os, "listdir", _perm_err)
    with pytest.raises(PermissionError):
        _inspect._safe_listdir(real_dir)

    def _eio_err(_p: Any) -> list[str]:
        raise OSError(errno.EIO, "input/output error")

    monkeypatch.setattr(os, "listdir", _eio_err)
    with pytest.raises(OSError) as exc_info:
        _inspect._safe_listdir(real_dir)
    assert exc_info.value.errno == errno.EIO


def test_t2_p1_05_probes_fail_closed_on_unreadable_ready_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    ready_idx = _ready_index.ReadyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    engine = _selector.QueueEngine(ready_idx, storage=durable, locks=store.locks, reader=store.reader)

    def _boom(*_a: Any, **_kw: Any) -> list[kernel.ScopeKey]:
        raise PermissionError(errno.EACCES, "ready dir unreadable")

    monkeypatch.setattr(_inspect, "discover_owner_scopes", _boom)

    demand = engine.probe_primary_demand(_mv(), 2, "gpu")
    assert demand.state is kernel.PrimaryDemandState.UNRESOLVED
    assert demand.witness is None
    assert demand.coverage_proof is None
    assert demand.coverage.state is _cov.CoverageState.UNVERIFIED
    assert demand.coverage.reason is not None
    assert demand.coverage.reason.code == _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.value

    quiescence = engine.probe_quiescence(_mv())
    assert quiescence.state == "unresolved"
    assert quiescence.quiescent is False
    assert quiescence.coverage_proof is None
    assert quiescence.coverage.state is _cov.CoverageState.UNVERIFIED
    assert quiescence.coverage.reason is not None
    assert quiescence.coverage.reason.code == _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.value


# ---------------------------------------------------------------------------
# T2-P1-01: Ready owner filtering before manifest read + resumable owner_offset
# ---------------------------------------------------------------------------


def _make_worker_entry(
    state: str = "active",
    scheduling_role: str = "primary",
) -> Any:
    return project.GroupWorkerEntry(
        state=state,  # type: ignore[arg-type]
        scheduling_role=scheduling_role,  # type: ignore[arg-type]
        gpu_limit_gpus=None,
        state_epoch=1,
    )


def _make_group(
    name: str,
    *,
    dispatch_state: str = "active",
    workers: dict[str, Any] | None = None,
) -> Any:
    return SimpleNamespace(
        name=kernel.GroupName(name),
        dispatch_state=dispatch_state,
        dispatch_epoch=1,
        worker_set_epoch=1,
        worker_set=workers or {},
        next_seq=2,
        cancellation_barriers=(),
        rev=kernel.Revision(1),
        cell_incarnation=kernel.Incarnation(f"inc-{name}"),
    )


def test_t2_p1_01_load_owners_filters_irrelevant_groups_before_manifest_read(tmp_path: Path) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    groups = {
        "g-inactive": _make_group("g-inactive", dispatch_state="paused", workers={"m1": _make_worker_entry()}),
        "g-nonmember": _make_group("g-nonmember", workers={"m2": _make_worker_entry()}),
        "g-borrow": _make_group("g-borrow", workers={"m1": _make_worker_entry(scheduling_role="borrow")}),
        "g-active": _make_group("g-active", workers={"m1": _make_worker_entry(scheduling_role="primary")}),
    }
    manifest_reads: list[str] = []

    class _FakeReadyIndex:
        def read_owner_manifest(
            self,
            scope_key: kernel.ScopeKey,
            *,
            view_root: str,
            view_root_digest: Any,
            budget: Any = None,
        ) -> Any:
            manifest_reads.append(scope_key.value)
            return SimpleNamespace(buckets={})

    class _FakeReader:
        def read_project_identity(self) -> Any:
            return SimpleNamespace(project_id=_PROJECT_ID)

        def read_group(self, group_name: kernel.GroupName, *, ensure_durable: bool = False) -> Any:
            return groups.get(group_name.value)

    engine = _selector.QueueEngine.__new__(_selector.QueueEngine)
    engine._layout = store.layout
    engine._ready_index = _FakeReadyIndex()  # type: ignore[assignment]
    engine._reader = _FakeReader()  # type: ignore[assignment]
    engine._storage = durable
    engine._locks = store.locks
    scopes = [kernel.ScopeKey(f"ready:group.{name}") for name in sorted(groups)]
    vector_map = {
        sc: SimpleNamespace(view_root="manifests/m1.json", view_root_digest=kernel.Digest("a" * 64)) for sc in scopes
    }
    owners, err, next_idx = engine._load_owners_resumable(
        scopes,
        kernel.MachineName("m1"),
        False,
        vector_map,  # type: ignore[arg-type]
    )
    assert err is None
    assert next_idx == len(scopes)
    assert manifest_reads == ["ready:group.g-active"]
    assert [o.owner_key for o in owners] == ["group.g-active"]


def test_t2_p1_01_load_owners_resumable_owner_offset_and_zero_progress_guard(tmp_path: Path) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    scopes = [kernel.ScopeKey(f"ready:group.g{i:03d}") for i in range(4)]
    groups = {f"g{i:03d}": _make_group(f"g{i:03d}", workers={"m1": _make_worker_entry()}) for i in range(4)}

    class _FakeReadyIndex:
        def __init__(self, fail_at: int) -> None:
            self.fail_at = fail_at
            self.calls = 0

        def read_owner_manifest(
            self,
            scope_key: kernel.ScopeKey,
            *,
            view_root: str,
            view_root_digest: Any,
            budget: Any = None,
        ) -> Any:
            if self.calls >= self.fail_at:
                raise _cov.ProjectionUnavailableError(
                    "budget_exhausted",
                    "ops exhausted",
                    reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                )
            self.calls += 1
            return SimpleNamespace(buckets={})

    class _FakeReader:
        def read_project_identity(self) -> Any:
            return SimpleNamespace(project_id=_PROJECT_ID)

        def read_group(self, group_name: kernel.GroupName, *, ensure_durable: bool = False) -> Any:
            return groups.get(group_name.value)

    vector_map = {
        sc: SimpleNamespace(view_root="manifests/m1.json", view_root_digest=kernel.Digest("b" * 64)) for sc in scopes
    }
    engine = _selector.QueueEngine.__new__(_selector.QueueEngine)
    engine._layout = store.layout
    engine._ready_index = _FakeReadyIndex(fail_at=2)  # type: ignore[assignment]
    engine._reader = _FakeReader()  # type: ignore[assignment]
    engine._storage = durable
    engine._locks = store.locks
    owners, err, next_idx = engine._load_owners_resumable(
        scopes,
        kernel.MachineName("m1"),
        False,
        vector_map,
        start_index=0,  # type: ignore[arg-type]
    )
    assert err is not None and err.reason is not None
    assert err.reason.code == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value
    assert len(owners) == 2
    assert next_idx == 2

    state = _selector._ScanState(
        waiting_task_ids=set(),
        pinned_prereq_entries={},
        observed_prereq_entries={},
        limit_blocked_group_usage={},
        budget_hit=True,
        owner_offset=next_idx,
    )
    cont = state.continuation()
    assert cont is not None
    assert cont["owner_offset"] == 2
    encoded = storage.canonical_json_bytes(cont, record_type="candidates_cursor")
    assert len(encoded) <= _selector.MAX_CONTINUATION_BYTES
    parsed = _selector._parse_continuation(cont)
    assert parsed[6] == 2


# ---------------------------------------------------------------------------
# T2-P1-03: Projection repair dynamic settlement reserve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prior_bytes", [2 * 1024, 10 * 1024, 18 * 1024])
def test_t2_p1_03_projection_repair_reserves_settlement_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior_bytes: int
) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    tid = _task_id(101)
    scope = project.observation_shard_scope_key(tid)
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId(f"repair-r5-{prior_bytes}"),
        obligation_kind="projection_repair",
        target_id=scope.value,
        tx_id=kernel.TxId(f"tx-r5-{prior_bytes}"),
        actor=_actor(),
        phase="init",
        payload={"scope_key": scope.value, "scope_incarnation": "inc-obs-1"},
        created_at=_UTC,
        due_at=_UTC,
    )
    assert enq.record is not None

    ctx = _runner_ctx(store)
    budget = _budget(items=16, ops=64, nbytes=256 * 1024)
    res_prior = budget.reserve(max_bytes=prior_bytes)
    assert res_prior is not None
    budget.commit(res_prior, actual_operations=0, actual_bytes=prior_bytes)

    captured_sub_bytes: list[int] = []

    def _fake_rebuild_step(
        _ctx: Any,
        _scope: Any,
        _domain: Any,
        _durable: Any,
        rebuild_budget: WorkBudget,
        _cursor: Any,
        _actor: Any,
    ) -> tuple[str, dict[str, Any] | None, Any, Any]:
        captured_sub_bytes.append(rebuild_budget.policy.bytes_limit)
        return "incomplete", {"phase": "scan_tasks"}, None, None

    monkeypatch.setattr(_lifecycle, "_run_resumable_rebuild_step", _fake_rebuild_step)
    result = _lifecycle.handle_projection_repair(ctx, enq.record, budget, actor=_actor())
    assert not result.completed
    assert len(captured_sub_bytes) == 1
    reserved = (256 * 1024 - prior_bytes) - captured_sub_bytes[0]
    assert reserved >= 64 * 1024


def test_t2_p1_03_projection_repair_dynamic_reserve_scales_with_outbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    tid = _task_id(102)
    scope = project.observation_shard_scope_key(tid)
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("repair-r5-large-outbox"),
        obligation_kind="projection_repair",
        target_id=scope.value,
        tx_id=kernel.TxId("tx-r5-large-outbox"),
        actor=_actor(),
        phase="init",
        payload={"scope_key": scope.value, "scope_incarnation": "inc-obs-1"},
        created_at=_UTC,
        due_at=_UTC,
    )
    assert enq.record is not None

    # Simulate a large outbox head file (> 64 KiB).
    big_outbox = store.layout.obligation_outbox_dir / "synthetic-big.json"
    big_outbox.write_bytes(b"x" * (70 * 1024))

    ctx = _runner_ctx(store)
    budget = _budget(items=16, ops=64, nbytes=256 * 1024)
    captured_sub_bytes: list[int] = []

    def _fake_rebuild_step(
        _ctx: Any,
        _scope: Any,
        _domain: Any,
        _durable: Any,
        rebuild_budget: WorkBudget,
        _cursor: Any,
        _actor: Any,
    ) -> tuple[str, dict[str, Any] | None, Any, Any]:
        captured_sub_bytes.append(rebuild_budget.policy.bytes_limit)
        return "incomplete", {"phase": "scan_tasks"}, None, None

    monkeypatch.setattr(_lifecycle, "_run_resumable_rebuild_step", _fake_rebuild_step)
    _lifecycle.handle_projection_repair(ctx, enq.record, budget, actor=_actor())
    assert len(captured_sub_bytes) == 1
    reserved = (256 * 1024) - captured_sub_bytes[0]
    expected_min = (
        8 * 1024
        + 2 * len(storage.canonical_json_bytes(enq.record.to_payload(), record_type="obligation_record"))
        + 2 * project.layout.OBLIGATION_OUTBOX_MAX_BYTES
    )
    assert reserved >= max(64 * 1024, expected_min)


# ---------------------------------------------------------------------------
# T2-P1-04: GC protects active candidate dep overflow pages + health fails closed
# ---------------------------------------------------------------------------


def test_t2_p1_04_gc_protects_active_candidate_dep_overflow_and_reclaims_abandoned(tmp_path: Path) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    tid = _task_id(201)
    scope = _dep_index.dependency_shard_scope_key(tid)
    dep_idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    dep_idx.rebuild_shard(scope.value.removeprefix("dep:"), actor=_actor(), updated_at=_UTC)

    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    cand_gen = "cand-1-abcdef012345"
    cand_dir = base_dir / _candidate_dir_rel(cand_gen)
    cand_dir.mkdir(parents=True, exist_ok=True)

    ovf_file = base_dir / "pages" / f"dep_overflow.{tid.value}.{cand_gen}.0000.json"
    ovf_file.parent.mkdir(parents=True, exist_ok=True)
    ovf_file.write_text("{}", encoding="utf-8")
    old_ts = _UTC.timestamp() - 3600.0
    os.utime(ovf_file, (old_ts, old_ts))

    ctx = _runner_ctx(store)

    # While candidate dir exists, GC MUST keep the overflow chunk even past grace period.
    deleted, exhausted = _lifecycle._sweep_cow_pages(
        ctx, scope, durable, _budget(items=64, ops=256), grace_seconds=60.0, retain_manifests=2
    )
    assert not exhausted
    assert deleted == 0
    assert ovf_file.exists()

    # Once candidate dir is removed (abandoned/reclaimed), GC sweeps the orphan overflow chunk.
    cand_dir.rmdir()
    deleted2, exhausted2 = _lifecycle._sweep_cow_pages(
        ctx, scope, durable, _budget(items=64, ops=256), grace_seconds=60.0, retain_manifests=2
    )
    assert not exhausted2
    assert deleted2 >= 1
    assert not ovf_file.exists()


def test_t2_p1_04_health_probe_fails_closed_on_missing_overflow_page(tmp_path: Path) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    prereq = _task_id(300)
    scope = _dep_index.dependency_shard_scope_key(prereq)
    hx = scope.value.removeprefix("dep:")
    dep_idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    dep_idx.rebuild_shard(hx, actor=_actor(), updated_at=_UTC)

    # Manually write a valid manifest whose single entry points to a non-existent overflow chunk.
    cow = dep_idx._cow(scope)
    fence = store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None
    missing_rel = f"pages/dep_overflow.{prereq.value}.r0000000001.json"
    bad_entry = _dep_index.DependencyReverseEntry(
        prereq,
        0,
        0,
        0,
        (),
        missing_rel,
        kernel.Digest("c" * 64),
    ).to_dict()
    page_ref = cow.write_page(
        incarnation=fence.scope_incarnation.value,
        page_rev=fence.rev.value + 1,
        page_index=0,
        entries=(bad_entry,),
        min_key=(prereq.value,),
        max_key=(prereq.value,),
    )
    manifest_path, manifest_digest = cow.write_manifest(
        incarnation=fence.scope_incarnation.value,
        rev=fence.rev.value + 1,
        page_refs=(page_ref,),
        extra_fields={"covered_graph_rev": 0, "entry_count": 1, "deletion_floors": {}},
    )
    # Point the live scope fence to the manifest with a dangling overflow chain.
    from qqtools.plugins.qexp.project.scope_fence import CommitScopeRebuildRequest

    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(scope)),
    ):
        fences.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=scope,
                expected_rev=kernel.ExpectedRevision(fence.rev),
                tx_id=kernel.TxId("tx-dangling-ovf"),
                covered_rev=fence.rev.value + 1,
                view_root=manifest_path,
                view_root_digest=manifest_digest,
                scope_incarnation=fence.scope_incarnation,
                domain_meta={"covered_graph_rev": 0},
                clear_tx_ids=(),
                updated_at=_UTC,
            ),
            actor=_actor(),
        )

    health = dep_idx.check_health_readonly(hx)
    assert len(health) == 1
    assert health[0].healthy is False
    assert health[0].coverage.state is _cov.CoverageState.UNVERIFIED


def test_t2_p1_01_batch_merge_preserves_owner0_priority_and_cross_slice_witness(tmp_path: Path) -> None:
    """Continuation round-trip preserves best_candidate, owner_vector_digest, and witness accumulators."""
    state = _selector._ScanState(
        waiting_task_ids=set(),
        pinned_prereq_entries={},
        observed_prereq_entries={},
        limit_blocked_group_usage={"g0": 2},
        min_aggregation_needed=4,
        min_exceeded_visible_needed=8,
        budget_hit=True,
        owner_offset=2,
        owner_batch_end=5,
        owner_vector_digest="d" * 64,
        best_candidate=(0, 5, _task_id(10).value, "ready:group.g0"),
        gather_blocked=True,
    )
    cont = state.continuation()
    assert cont is not None
    assert cont["owner_offset"] == 2
    assert cont["owner_batch_end"] == 5
    assert cont["owner_vector_digest"] == "d" * 64
    assert cont["best_candidate"] == [0, 5, _task_id(10).value, "ready:group.g0"]
    assert cont["min_aggregation_needed"] == 4
    assert cont["min_exceeded_visible_needed"] == 8
    assert cont["limit_blocked_group_usage"] == {"g0": 2}
    assert cont["gather_blocked"] is True
    parsed = _selector._parse_continuation(cont)
    assert parsed[6] == 2
    assert parsed[7] == 5
    assert parsed[8] == "d" * 64
    assert parsed[9] == (0, 5, _task_id(10).value, "ready:group.g0")
    assert parsed[10] == 4
    assert parsed[11] == 8
    assert parsed[12] == {"g0": 2}
    assert parsed[13] is True
    assert len(storage.canonical_json_bytes(cont, record_type="candidates_cursor")) <= _selector.MAX_CONTINUATION_BYTES


def test_t2_p1_03_projection_repair_shortens_child_deadline_and_ops_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    tid = _task_id(105)
    scope = project.observation_shard_scope_key(tid)
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("repair-r5-deadline"),
        obligation_kind="projection_repair",
        target_id=scope.value,
        tx_id=kernel.TxId("tx-r5-deadline"),
        actor=_actor(),
        phase="init",
        payload={"scope_key": scope.value, "scope_incarnation": "inc-obs-1"},
        created_at=_UTC,
        due_at=_UTC,
    )
    assert enq.record is not None

    ctx = _runner_ctx(store)
    budget = _budget(items=16, ops=64, nbytes=256 * 1024, soft_deadline_ms=50)
    captured: list[WorkBudget] = []

    def _fake_rebuild_step(
        _ctx: Any,
        _scope: Any,
        _domain: Any,
        _durable: Any,
        rebuild_budget: WorkBudget,
        _cursor: Any,
        _actor: Any,
    ) -> tuple[str, dict[str, Any] | None, Any, Any]:
        captured.append(rebuild_budget)
        return "incomplete", {"phase": "scan_tasks"}, None, None

    monkeypatch.setattr(_lifecycle, "_run_resumable_rebuild_step", _fake_rebuild_step)
    _lifecycle.handle_projection_repair(ctx, enq.record, budget, actor=_actor())
    assert len(captured) == 1
    child = captured[0]
    assert child.policy.operations_limit == 64 - 16
    assert child.policy.soft_deadline_ms < 50
    expected_full_reserve = (
        8 * 1024
        + 2 * project.layout.OBLIGATION_ITEM_MAX_BYTES
        + 2 * project.layout.OBLIGATION_OUTBOX_MAX_BYTES
        + 2 * project.obligations.OBLIGATION_RETIRED_MAX_BYTES
        + 16 * 1024
    )
    assert 256 * 1024 - child.policy.bytes_limit >= expected_full_reserve


def test_t2_p1_04_gc_reclaims_overflow_of_stale_abandoned_candidate_dir(tmp_path: Path) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    tid = _task_id(205)
    scope = _dep_index.dependency_shard_scope_key(tid)
    dep_idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    dep_idx.rebuild_shard(scope.value.removeprefix("dep:"), actor=_actor(), updated_at=_UTC)

    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    cand_gen = "cand-2-fedcba987654"
    cand_dir = base_dir / _candidate_dir_rel(cand_gen)
    cand_dir.mkdir(parents=True, exist_ok=True)
    ovf_file = base_dir / "pages" / f"dep_overflow.{tid.value}.{cand_gen}.0000.json"
    ovf_file.parent.mkdir(parents=True, exist_ok=True)
    ovf_file.write_text("{}", encoding="utf-8")

    old_ts = _UTC.timestamp() - 3600.0
    os.utime(ovf_file, (old_ts, old_ts))
    os.utime(cand_dir, (old_ts, old_ts))

    ctx = _runner_ctx(store)
    deleted, exhausted = _lifecycle._sweep_cow_pages(
        ctx, scope, durable, _budget(items=64, ops=256), grace_seconds=60.0, retain_manifests=2
    )
    assert not exhausted
    assert deleted >= 1
    assert not ovf_file.exists()


def test_t2_p1_04_verify_overflow_chain_rejects_missing_intermediate_chunk(tmp_path: Path) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    prereq = _task_id(305)
    scope = _dep_index.dependency_shard_scope_key(prereq)
    dep_idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    cow = dep_idx._cow(scope)
    missing_c1 = f"pages/dep_overflow.{prereq.value}.r0000000001.c0001.json"
    c0_rel = f"pages/dep_overflow.{prereq.value}.r0000000001.json"
    c0_ref = cow.write_page(
        incarnation="inc-1",
        page_rev=1,
        page_index=0,
        entries=(
            {
                "prereq_task_id": prereq.value,
                "source_graph_rev": 0,
                "dependent_task_ids": [_task_id(306).value],
                "next_overflow_rel": missing_c1,
                "next_overflow_digest": "e" * 64,
            },
        ),
        min_key=(prereq.value, 0),
        max_key=(prereq.value, 0),
        rel_path=c0_rel,
    )
    with pytest.raises((FileNotFoundError, _cov.ProjectionUnavailableError)):
        _dep_index._verify_overflow_chain(cow, prereq, c0_rel, c0_ref.content_digest, budget=_budget())


def test_t2_p1_04_write_ovf_chunk_refreshes_cand_dir_mtime_without_attr_error(tmp_path: Path) -> None:
    """Calling _write_ovf_chunk must touch cand_dir mtime without AttributeError."""
    from qqtools.plugins.qexp.project.scope_fence import ScopeEvidence
    from qqtools.plugins.qexp.projections.coverage.cow_pages import CowCandidateState

    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    prereq = _task_id(401)
    scope = _dep_index.dependency_shard_scope_key(prereq)
    hx = scope.value.removeprefix("dep:")
    dep_idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    cow = dep_idx._cow(scope)
    cand_gen = "cand-7-112233445566"
    cand_dir = _cov.default_leaf_base_dir(store.layout, scope) / _candidate_dir_rel(cand_gen)
    cand_dir.mkdir(parents=True, exist_ok=True)
    old_ts = _UTC.timestamp() - 3600.0
    os.utime(cand_dir, (old_ts, old_ts))

    cur = _dep_index.DependencyRebuildCursor(
        shard_hex=hx,
        phase="emit_pages",
        graph_rev=0,
        graph_incarnation=None,
        scope_evidence=ScopeEvidence(
            scope_key=scope,
            exists=False,
            scope_incarnation=None,
            cell_incarnation=None,
            rev=0,
            covered_rev=0,
            view_root=None,
            view_root_digest=None,
            domain_meta_digest=kernel.Digest("0" * 64),
            pending_count=0,
            pending_digest=kernel.Digest("0" * 64),
        ),
        candidate=CowCandidateState(
            candidate_gen=cand_gen,
            incarnation="inc-cand-7",
            target_rev=1,
            pages_written=0,
            entries_written=0,
            source_evidence_digest=kernel.Digest("0" * 64),
            source_scope_rev=0,
            page_refs_chain_digest=kernel.Digest("0" * 64),
        ),
        verify_page_idx=0,
    )
    ovf_rel, ovf_dig = dep_idx._write_ovf_chunk(
        cow,
        cur,
        prereq,
        [_task_id(402).value],
        next_rel=None,
        next_dig=None,
        chunk_idx=0,
        budget=_budget(),
    )
    assert ovf_rel.endswith(f"{cand_gen}.0000.json")
    assert ovf_dig is not None
    assert cand_dir.stat().st_mtime > old_ts

    # Verify strict validation on verify_page_idx.
    d = cur.to_dict()
    d["verify_page_idx"] = 3
    assert _dep_index.DependencyRebuildCursor.from_dict(d).verify_page_idx == 3
    d["verify_page_idx"] = -1
    with pytest.raises(_cov.ProjectionUnavailableError):
        _dep_index.DependencyRebuildCursor.from_dict(d)


def test_t2_p1_03_real_projection_repair_commits_cursor_under_256k_budget(tmp_path: Path) -> None:
    """Real handle_projection_repair + commit_obligation_step persists progress under 256 KiB."""
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest, ObligationKey

    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)

    tid = _task_id(501)
    scope = project.observation_shard_scope_key(tid)
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("repair-r5-real-256k"),
        obligation_kind="projection_repair",
        target_id=scope.value,
        tx_id=kernel.TxId("tx-r5-real-256k"),
        actor=_actor(),
        phase="init",
        payload={"scope_key": scope.value, "scope_incarnation": "inc-obs-1"},
        created_at=_UTC,
        due_at=_UTC,
    )
    assert enq.record is not None

    ctx = _runner_ctx(store)
    budget = _budget(items=16, ops=64, nbytes=256 * 1024, soft_deadline_ms=50)
    step = _lifecycle.handle_projection_repair(ctx, enq.record, budget, actor=_actor())
    outcome = obl_store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=ObligationKey(
                obligation_id=enq.record.obligation_id,
                generation=enq.record.generation,
                phase=enq.record.phase,
                expected_cursor_digest=enq.record.cursor_digest,
                expected_progress_rev=enq.record.progress_rev,
            ),
            tx_id=kernel.TxId("tx-r5-real-256k-step1"),
            next_state=step.next_state,
            next_phase=step.next_phase,
            next_cursor=step.next_cursor,
            next_due_at=_UTC,
            updated_at=_UTC,
            wait_scope=step.wait_scope,
        ),
        actor=_actor(),
        budget=budget,
    )
    assert outcome.status == "committed"
    assert outcome.record is not None
