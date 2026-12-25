"""Integration tests for W4-A: resumable audit rebuilds, budget conservation, and AuditReport verdict (N05, N06, D01)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.dependency_graph import DependencyGraphStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import coverage as cov
from qqtools.plugins.qexp.projections import dependencies as deps
from qqtools.plugins.qexp.projections import observation as obs
from qqtools.plugins.qexp.projections import ready as rdy
from qqtools.plugins.qexp.projections import runner
from qqtools.plugins.qexp.projections.runner import audit as audit_mod

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-w4a-audit")
_MACHINE = kernel.MachineName("gpu-01")
_RUNTIME = kernel.RuntimeId("a" * 64)
_HOST = kernel.HostId("host-a")
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _budget(items: int = 64, ops: int = 256, bytes_limit: int = 4 * 1024 * 1024) -> kernel.WorkBudget:
    tick = [0]

    def _clock() -> int:
        tick[0] += 10_000
        return tick[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=bytes_limit,
            soft_deadline_ms=5_000,
            initial_batch_size=min(4, items),
        ),
        clock_ns=_clock,
    )


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _make_store(tmp_path: Path) -> tuple[project.ProjectStore, runner.RunnerContext]:
    root = tmp_path / "shared" / ".qexp"
    durable = storage.DurableStore()
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_CLI, project_id=_PROJECT_ID, updated_at=_T0)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME,
            shared_root=root,
            host_id=_HOST,
            now_utc=_T0,
        ),
        actor=_CLI,
    )
    ctx = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
    )
    return store, ctx


def _put_task(
    store: project.ProjectStore,
    task_id: kernel.TaskId,
    *,
    phase: str = "queued",
    queue_rank: int | None = 10,
) -> TaskAggregate:
    durable = storage.DurableStore()
    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    task_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    ptx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=None,
        phase=phase,  # type: ignore[arg-type]
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_digest(task_id.value),
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE),
        scheduling=TaskSchedulingState(ready_generation=1, queue_rank=queue_rank),
        phase_changed_at=_T0_STR,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"tx-{task_id.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_CLI,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _rebuild_all_projections(store: project.ProjectStore) -> None:
    durable = storage.DurableStore()
    layout = store.layout
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    dep_graph = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=durable,
        locks=store.locks,
        task_store=TaskCellStore(layout, storage=durable, locks=store.locks),
    )
    dep_graph_snap = dep_graph.read_dependency_graph(ensure_durable=True)
    for scope_key, meta in (
        (kernel.ScopeKey("ready:catalog"), {"owner_keys_digest": storage.canonical_json_digest([])}),
        (kernel.ScopeKey("dep:graph"), {"covered_graph_rev": dep_graph_snap.graph_rev}),
    ):
        existing = store.reader.read_scope_fence(scope_key, ensure_durable=True)
        if existing is None or existing.covered_rev != existing.rev.value or existing.pending:
            exp_rev = kernel.Revision(0) if existing is None else existing.rev
            clear_ids = () if existing is None else tuple(intent.tx_id for intent in existing.pending.values())
            with (
                store.locks.shared(store.locks.schema_key(), create=False),
                store.locks.exclusive(store.locks.scope_key(scope_key)),
            ):
                fences.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope_key,
                        expected_rev=kernel.ExpectedRevision(exp_rev),
                        tx_id=kernel.TxId(f"tx-clean-{scope_key.value.replace(':', '-')}"),
                        covered_rev=exp_rev.value + 1,
                        domain_meta=meta,
                        clear_tx_ids=clear_ids,
                        updated_at=_T0_STR,
                    ),
                    actor=_CLI,
                )
    obs_idx = obs.ObservationIndex(layout, project_id=_PROJECT_ID, storage=durable, project_store=store)
    dep_idx = deps.DependencyIndex(layout, project_id=_PROJECT_ID, storage=durable, project_store=store)
    rdy_idx = rdy.ReadyIndex(layout, project_id=_PROJECT_ID, storage=durable, project_store=store)
    for i in range(project.OBSERVATION_SHARD_COUNT):
        obs_idx.rebuild_shard(f"{i:02x}", actor=_CLI, updated_at=_T0)
    for i in range(project.DEPENDENCY_SHARD_COUNT):
        dep_idx.rebuild_shard(f"{i:02x}", actor=_CLI, updated_at=_T0)
    for p in sorted((layout.scheduling_scopes_dir).iterdir()) if layout.scheduling_scopes_dir.exists() else ():
        if p.name != "catalog" and not p.name.startswith("gather."):
            rdy_idx.rebuild_owner(kernel.ScopeKey(f"ready:{p.name}"), actor=_CLI, updated_at=_T0)


def test_audit_report_fields_healthy_and_partial_current_phase(tmp_path: Path) -> None:
    store, ctx = _make_store(tmp_path)
    for i in range(1, 5):
        _put_task(store, _task_id(i), phase="queued", queue_rank=i)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 4))
    _rebuild_all_projections(store)

    coord = runner.FullAuditCoordinator(cursor_path=store.layout.obligations_dir / "audit_cursor.json")
    seen_audit_ids: set[str] = set()
    saw_tasks_active = False
    cursor: str | None = None
    report: runner.AuditReport | None = None
    for _ in range(200):
        b = _budget(items=1, ops=16)
        report = coord.advance(ctx, b, actor=_CLI, cursor=cursor)
        assert report.audit_id is not None and report.audit_id.startswith("audit-")
        seen_audit_ids.add(report.audit_id)
        assert report.budget_state == b.snapshot()
        assert report.next_due_at is None
        assert report.findings_omitted == 0
        if report.incomplete:
            assert report.outcome == "partial"
            assert report.healthy is False
            assert report.blocked_count == 0
            # current_phase must come from phase_index, NEVER phases_completed[-1]
            expected_phase = audit_mod.FULL_AUDIT_PHASE_ORDER[len(report.phases_completed)]
            assert report.current_phase == expected_phase
            if report.current_phase == "tasks":
                saw_tasks_active = True
                assert report.phases_completed[-1] == "groups"
            cursor = report.next_cursor
        else:
            assert report.outcome == "completed"
            assert report.healthy is True
            assert report.blocked_count == 0
            assert report.current_phase == "final_verification"
            assert report.phases_completed == audit_mod.FULL_AUDIT_PHASE_ORDER
            assert report.next_cursor is None
            break

    assert report is not None and not report.incomplete
    assert saw_tasks_active
    assert len(seen_audit_ids) == 1


def test_audit_uses_resumable_rebuild_steps_with_caller_budget_and_no_standalone_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, ctx = _make_store(tmp_path)
    tid = _task_id(10)
    _put_task(store, tid, phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 1))
    _rebuild_all_projections(store)

    # Mark ready owner, obs shard, and dep shard unhealthy by removing their manifests/scopes.
    obs_shard = project.observation_shard_scope_key(tid).value.split(":")[1]
    dep_shard = f"{0:02x}"
    obs_scope = kernel.ScopeKey(f"obs:{obs_shard}")
    dep_scope = kernel.ScopeKey(f"dep:{dep_shard}")
    ready_scope = project.ready_owner_scope_key(
        kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,))
    )
    rdy.ReadyIndex(
        store.layout, project_id=_PROJECT_ID, storage=storage.DurableStore(), project_store=store
    ).rebuild_owner(ready_scope, actor=_CLI, updated_at=_T0)
    for sk in (obs_scope, dep_scope, ready_scope):
        store.bump_scope_fences(
            project.BumpScopeFencesRequest(
                tx_id=kernel.TxId(f"tx-dirty-{sk.value.replace(':', '-').replace('.', '-')}"),
                touches=(
                    project.ScopeTouch(
                        scope_key=sk,
                        entity_kind="dependency" if sk.value.startswith("dep:") else "task",
                        subject_id=tid.value,
                        min_source_rev=0 if sk.value.startswith("dep:") else 1,
                        op_kind="upsert",
                    ),
                ),
                updated_at=_T0_STR,
            ),
            actor=_CLI,
        )

    step_calls: list[tuple[str, kernel.WorkBudget]] = []
    compact_calls: list[kernel.WorkBudget] = []
    orig_rdy_step = rdy.ReadyIndex.rebuild_owner_step
    orig_obs_step = obs.ObservationIndex.rebuild_shard_step
    orig_dep_step = deps.DependencyIndex.rebuild_shard_step
    orig_compact = store.compact_authority_cell

    def _forbid_legacy(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Legacy unbudgeted rebuild_owner/rebuild_shard must not be called by audit!")

    def _spy_rdy(
        self: rdy.ReadyIndex, owner_scope_key: kernel.ScopeKey, *, budget: kernel.WorkBudget, **kw: Any
    ) -> Any:
        step_calls.append(("ready", budget))
        return orig_rdy_step(self, owner_scope_key, budget=budget, **kw)

    def _spy_obs(self: obs.ObservationIndex, shard_hex: str, *, budget: kernel.WorkBudget, **kw: Any) -> Any:
        step_calls.append(("obs", budget))
        return orig_obs_step(self, shard_hex, budget=budget, **kw)

    def _spy_dep(
        self: deps.DependencyIndex, shard_hex: str, *, budget: kernel.WorkBudget | None = None, **kw: Any
    ) -> Any:
        assert budget is not None
        step_calls.append(("dep", budget))
        return orig_dep_step(self, shard_hex, budget=budget, **kw)

    def _spy_compact(kind: str, key: str, *, budget: kernel.WorkBudget, **kw: Any) -> Any:
        compact_calls.append(budget)
        return orig_compact(kind, key, budget=budget, **kw)

    orig_read_fence = ctx.reader.read_scope_fence

    def _spy_read_fence(scope_key: kernel.ScopeKey, **kw: Any) -> Any:
        real = orig_read_fence(scope_key, **kw)
        if scope_key.value == obs_shard_key and real is not None and kw.get("ensure_durable") is False:
            return replace(
                real,
                rev=kernel.Revision(kernel.ProtocolBounds.CAS_NO_REUSE_DEPTH_THRESHOLD + 5),
                covered_rev=kernel.ProtocolBounds.CAS_NO_REUSE_DEPTH_THRESHOLD + 5,
            )
        return real

    obs_shard_key = f"obs:{obs_shard}"
    monkeypatch.setattr(rdy.ReadyIndex, "rebuild_owner", _forbid_legacy)
    monkeypatch.setattr(obs.ObservationIndex, "rebuild_shard", _forbid_legacy)
    monkeypatch.setattr(deps.DependencyIndex, "rebuild_shard", _forbid_legacy)
    monkeypatch.setattr(rdy.ReadyIndex, "rebuild_owner_step", _spy_rdy)
    monkeypatch.setattr(obs.ObservationIndex, "rebuild_shard_step", _spy_obs)
    monkeypatch.setattr(deps.DependencyIndex, "rebuild_shard_step", _spy_dep)
    monkeypatch.setattr(store, "compact_authority_cell", _spy_compact)
    monkeypatch.setattr(ctx.reader, "read_scope_fence", _spy_read_fence)

    caller_budget = _budget(items=256, ops=1024)
    rep = runner.FullAuditCoordinator().advance(
        ctx,
        caller_budget,
        actor=_CLI,
        repair_projections=True,
    )
    assert not rep.incomplete
    assert rep.healthy is True
    assert rep.outcome == "completed"
    assert rep.blocked_count == 0
    assert rep.budget_state == caller_budget.snapshot()

    called_kinds = {k for k, _ in step_calls}
    assert called_kinds == {"ready", "obs", "dep"}
    for _kind, b in step_calls:
        assert b is caller_budget
    assert compact_calls
    for cb in compact_calls:
        assert cb._parent is caller_budget
        assert cb.policy.operations_limit == caller_budget.policy.operations_limit
        assert cb.policy.bytes_limit == caller_budget.policy.bytes_limit
        assert cb.policy.soft_deadline_ms == caller_budget.policy.soft_deadline_ms


def test_audit_cold_resume_across_tight_rebuild_budget(tmp_path: Path) -> None:
    store, ctx = _make_store(tmp_path)
    for i in range(1, 4):
        _put_task(store, _task_id(20 + i), phase="queued", queue_rank=i)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 3))
    _rebuild_all_projections(store)

    tid = _task_id(21)
    obs_scope = project.observation_shard_scope_key(tid)
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            tx_id=kernel.TxId("tx-dirty-obs-tight"),
            touches=(
                project.ScopeTouch(
                    scope_key=obs_scope,
                    entity_kind="task",
                    subject_id=tid.value,
                    min_source_rev=1,
                    op_kind="upsert",
                ),
            ),
            updated_at=_T0_STR,
        ),
        actor=_CLI,
    )

    cursor_path = store.layout.obligations_dir / "tight_audit_cursor.json"
    saw_nested_rb = False
    report: runner.AuditReport | None = None

    # Step 1: advance until projections phase, then use tight ops=20 so rebuild splits across cold resumes
    for _step in range(400):
        # Fresh coordinator instance simulates cold process restart between every slice
        coord = runner.FullAuditCoordinator(cursor_path=cursor_path)
        ops = 20
        b = _budget(items=16, ops=ops)
        report = coord.advance(ctx, b, actor=_CLI, repair_projections=True)
        assert report.budget_state == b.snapshot()
        if report.incomplete:
            assert report.next_cursor is not None
            payload = json.loads(report.next_cursor)
            if payload["phase_index"] == audit_mod.FULL_AUDIT_PHASE_ORDER.index("projections"):
                if "rb" in payload["inner_meta"]:
                    saw_nested_rb = True
        else:
            break

    assert report is not None and not report.incomplete
    assert report.healthy is True
    assert report.outcome == "completed"
    assert report.blocked_count == 0
    assert saw_nested_rb, "Expected nested rebuild cursor to be persisted and resumed by a fresh coordinator"
    assert not cursor_path.exists()


def test_audit_blocked_count_and_findings_omitted_when_truncated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, ctx = _make_store(tmp_path)
    _rebuild_all_projections(store)

    # Create > _MAX_FINDINGS (128) corrupt task directories
    total_corrupt = audit_mod._MAX_FINDINGS + 12
    corrupt_ids: set[str] = set()
    for i in range(total_corrupt):
        tid = _task_id(1000 + i)
        corrupt_ids.add(tid.value)
        (store.layout.tasks_dir / tid.value).mkdir(parents=True, exist_ok=True)

    orig_read_task = ctx.reader.read_task

    def _corrupt_read(task_id: kernel.TaskId, **kw: Any) -> Any:
        if task_id.value in corrupt_ids:
            raise kernel.FailClosedError("task_head_corrupt", f"Corrupt task {task_id.value}.")
        return orig_read_task(task_id, **kw)

    monkeypatch.setattr(ctx.reader, "read_task", _corrupt_read)

    rep = runner.FullAuditCoordinator().advance(
        ctx,
        _budget(items=2000, ops=4000, bytes_limit=16 * 1024 * 1024),
        actor=_CLI,
        repair_projections=False,
    )
    assert not rep.incomplete
    assert rep.healthy is False
    assert rep.outcome == "blocked"
    assert len(rep.findings) <= audit_mod._MAX_FINDINGS
    assert rep.findings_omitted >= 12
    assert rep.blocked_count >= total_corrupt
    assert rep.blocked_count > len(rep.findings)


def test_audit_partial_with_error_sets_outcome_blocked(tmp_path: Path) -> None:
    store, ctx = _make_store(tmp_path)
    # Remove schema.lock so the very first check in phase 0 records a critical finding, then stop incomplete.
    os.unlink(store.layout.schema_lock_file)

    rep = runner.FullAuditCoordinator().advance(
        ctx,
        _budget(items=1, ops=6),
        actor=_CLI,
        repair_projections=False,
    )
    assert rep.incomplete is True
    assert rep.healthy is False
    assert rep.blocked_count >= 1
    assert rep.outcome == "blocked"
    assert rep.current_phase == "format_identity"


def test_project_audit_engine_readonly_populates_report_fields(tmp_path: Path) -> None:
    store, ctx = _make_store(tmp_path)
    _put_task(store, _task_id(50), phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 1))
    _rebuild_all_projections(store)

    engine = runner.ProjectAuditEngine()

    # Complete healthy readonly audit
    b_full = _budget(items=256, ops=1024)
    rep_ok = engine.verify_shared_integrity(ctx, budget=b_full)
    assert not rep_ok.incomplete
    assert rep_ok.healthy is True
    assert rep_ok.outcome == "completed"
    assert rep_ok.audit_id == "readonly-verify"
    assert rep_ok.current_phase == "final_verification"
    assert rep_ok.blocked_count == 0
    assert rep_ok.findings_omitted == 0
    assert rep_ok.budget_state == b_full.snapshot()

    # Tight budget readonly audit stops mid-phase with accurate current_phase and outcome="partial"
    b_tight = _budget(items=1, ops=6)
    rep_tight = engine.verify_shared_integrity(ctx, budget=b_tight)
    assert rep_tight.incomplete is True
    assert rep_tight.healthy is False
    assert rep_tight.outcome == "partial"
    assert rep_tight.blocked_count == 0
    assert rep_tight.current_phase == "format_identity"
    assert rep_tight.next_cursor is None
    assert rep_tight.budget_state == b_tight.snapshot()

    # Restricted include_projections=False run reports outcome="partial" with no bogus cursor
    rep_no_proj = engine.verify_shared_integrity(ctx, include_projections=False, budget=_budget(items=256, ops=1024))
    assert rep_no_proj.incomplete is True
    assert rep_no_proj.healthy is False
    assert rep_no_proj.blocked_count == 0
    assert rep_no_proj.outcome == "partial"
    assert rep_no_proj.coverage.state is cov.CoverageState.PARTIAL
    assert rep_no_proj.next_cursor is None
    assert "projections" not in rep_no_proj.phases_completed


def test_audit_undersized_policy_advances_and_records_incomplete_finding(tmp_path: Path) -> None:
    store, ctx = _make_store(tmp_path)
    tid = _task_id(60)
    _put_task(store, tid, phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 1))
    _rebuild_all_projections(store)

    obs_scope = project.observation_shard_scope_key(tid)
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            tx_id=kernel.TxId("tx-dirty-undersized"),
            touches=(
                project.ScopeTouch(
                    scope_key=obs_scope,
                    entity_kind="task",
                    subject_id=tid.value,
                    min_source_rev=1,
                    op_kind="upsert",
                ),
            ),
            updated_at=_T0_STR,
        ),
        actor=_CLI,
    )

    cursor: str | None = None
    report: runner.AuditReport | None = None
    for _ in range(300):
        # Permanently < MIN_REBUILD_STEP_OPS (16), AND items_limit=1 so a second probe cannot be admitted
        b = _budget(items=1, ops=8)
        report = runner.FullAuditCoordinator().advance(ctx, b, actor=_CLI, cursor=cursor, repair_projections=True)
        if not report.incomplete:
            break
        cursor = report.next_cursor

    assert report is not None and not report.incomplete
    assert report.healthy is False
    assert report.outcome == "blocked"
    assert report.blocked_count >= 1
    assert obs_scope in report.coverage.dirty_scope_ids
    assert any(f.code == "projection_repair_incomplete" for f in report.findings)


def test_audit_cursor_decode_rejects_mismatched_and_malformed_nested_rb() -> None:
    def _encode_body(phase_index: int, inner_key: str | None, inner_meta: dict[str, Any], **extra: Any) -> str:
        state = audit_mod._AuditState.new(_PROJECT_ID.value, "audit-rb-test", _T0_STR)
        state.d["phase_index"] = phase_index
        state.d["completed_phases"] = list(audit_mod.FULL_AUDIT_PHASE_ORDER[:phase_index])
        state.d["inner_key"] = inner_key
        state.d["inner_meta"] = inner_meta
        for k, v in extra.items():
            state.d[k] = v
        return state.encode()

    proj_idx = audit_mod.FULL_AUDIT_PHASE_ORDER.index("projections")
    stamps = {"indexes/ready/owners": [1, 2, 3], "scheduling/scopes": [1, 2, 3]}

    # (a) Mismatched rb.target ("01" while active idx is 0 -> "00")
    bad_target = _encode_body(
        proj_idx,
        "obs",
        {"idx": 0, "rb": {"kind": "obs", "target": "01", "cur": {}}},
        dir_stamps=stamps,
    )
    with pytest.raises(kernel.ValidationError, match="invalid_audit_cursor|shard"):
        audit_mod._AuditState.decode(bad_target, _PROJECT_ID)

    # (b) Matching target but malformed empty rb.cur dict
    bad_cur = _encode_body(
        proj_idx,
        "obs",
        {"idx": 0, "rb": {"kind": "obs", "target": "00", "cur": {}}},
        dir_stamps=stamps,
    )
    with pytest.raises(kernel.ValidationError, match="invalid_audit_cursor|shard"):
        audit_mod._AuditState.decode(bad_cur, _PROJECT_ID)

    # (c) Unexpected rb metadata in dependencies phase
    dep_idx = audit_mod.FULL_AUDIT_PHASE_ORDER.index("dependencies")
    bad_dep = _encode_body(
        dep_idx,
        "shards",
        {"rb": {"kind": "dep", "target": "00", "cur": {}}},
        dep_dig="a" * 64,
    )
    with pytest.raises(kernel.ValidationError, match="invalid_audit_cursor|dep state"):
        audit_mod._AuditState.decode(bad_dep, _PROJECT_ID)

    # (d) Unhashable rb.kind (e.g. list from tampered JSON) fails with ValidationError, not TypeError
    bad_kind = _encode_body(
        proj_idx,
        "obs",
        {"idx": 0, "rb": {"kind": [], "target": "00", "cur": {}}},
        dir_stamps=stamps,
    )
    with pytest.raises(kernel.ValidationError, match="invalid_audit_cursor|shard"):
        audit_mod._AuditState.decode(bad_kind, _PROJECT_ID)


def test_audit_multi_op_admission_charges_real_ops(tmp_path: Path) -> None:
    store, ctx = _make_store(tmp_path)
    _put_task(store, _task_id(70), phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 1))
    _rebuild_all_projections(store)

    # format_identity header needs 6 ops (lock probe + schema + identity + 3 policies)
    b_too_small = _budget(items=1, ops=5)
    rep_paused = runner.FullAuditCoordinator().advance(ctx, b_too_small, actor=_CLI)
    assert rep_paused.incomplete is True
    assert rep_paused.current_phase == "format_identity"
    assert b_too_small.snapshot().operations_consumed == 0

    b_exact = _budget(items=1, ops=6)
    rep_header = runner.FullAuditCoordinator().advance(ctx, b_exact, actor=_CLI)
    assert rep_header.incomplete is True
    assert b_exact.snapshot().operations_consumed == 6

    # Read-only _phase_rank (ranks already in bounds) must commit 1 op, not 2
    rank_state = audit_mod._AuditState.new(_PROJECT_ID.value, "audit-rank-ops", _T0_STR)
    rank_state.d["observed_ranks_seen"] = True
    rank_state.d["observed_min_rank"] = 1
    rank_state.d["observed_max_rank"] = 1
    rank_budget = _budget(items=1, ops=4)
    rank_env = audit_mod._PhaseEnv(
        state=rank_state,
        layout=ctx.layout,
        project_id=_PROJECT_ID,
        reader=ctx.reader,
        durable=storage.DurableStore(),
        locks=store.locks,
        budget=rank_budget,
        options=audit_mod._AuditRunOptions(
            ctx=ctx,
            actor=_CLI,
            now_utc=_T0,
            retry_intervention=False,
            repair_projections=False,
        ),
    )
    assert audit_mod._phase_rank(rank_env) is True
    assert rank_budget.snapshot().operations_consumed == 1
