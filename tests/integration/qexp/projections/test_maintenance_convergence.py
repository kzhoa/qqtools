"""Cross-module maintenance convergence integration tests (N05, N06, D01, D16).

Covers:
1. Multi-process independent advancement of ``FullAuditCoordinator`` from durable cursor
   and strict parent ``WorkBudget`` accounting across delegated rebuild steps.
2. Mid-audit directory mutation detection (``dir_changed``) and crash recovery from a
   persisted nested projection-rebuild (``rb``) cursor.
3. Multi-page outbox continuation under tight ``WorkBudget`` and D16 deterministic
   shared retry backoff / wait-scope isolation.
4. D01 end-to-end CLI ``admin repair --max-work-items 8 --json`` recovery loop including
   ``--strict`` exit codes.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.commands import admin_ops
from qqtools.plugins.qexp.entry import cli as entry_cli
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
from qqtools.plugins.qexp.projections.coverage import cow_pages
from qqtools.plugins.qexp.projections.runner import engine as runner_engine
from qqtools.plugins.qexp.projections.runner.handlers_lifecycle import (
    LOCAL_BLOCKER_RETRY_SECONDS,
    PEER_LOCAL_RETRY_SECONDS,
)
from qqtools.plugins.qexp.projections.runner.handlers_workloads import WorkloadStepResult
from qqtools.plugins.qexp.projections.runner.local_eligibility import LocalEligibilityStore

_T0 = datetime(2026, 12, 24, 15, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T15:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-w6b-converge")
_MACHINE = kernel.MachineName("gpu-01")
_RUNTIME = kernel.RuntimeId("a" * 64)
_HOST = kernel.HostId("host-a")
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _budget(
    *,
    items: int = 8,
    ops: int = 256,
    bytes_limit: int = 4 * 1024 * 1024,
    soft_deadline_ms: int = 5_000,
) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=bytes_limit,
            soft_deadline_ms=soft_deadline_ms,
            initial_batch_size=min(4, items),
        ),
        clock_ns=time.monotonic_ns,
    )


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _make_project(
    tmp_path: Path,
    *,
    with_eligibility: bool = False,
) -> tuple[project.ProjectStore, runner.RunnerContext, project.ObligationStore, LocalEligibilityStore | None]:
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
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    elig_path: Path | None = None
    elig_store: LocalEligibilityStore | None = None
    if with_eligibility:
        elig_root = tmp_path / "local"
        elig_path = elig_root / "maintenance-cursors" / f"outbox-eligibility-{_PROJECT_ID.value}.json"
        elig_store = LocalEligibilityStore(elig_root, project_key=_PROJECT_ID.value, file_path=elig_path)
    ctx = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        local_eligibility_path=elig_path,
        locks=store.locks.hierarchy,
    )
    return store, ctx, obl_store, elig_store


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
    for p in sorted(layout.scheduling_scopes_dir.iterdir()) if layout.scheduling_scopes_dir.exists() else ():
        if p.name != "catalog" and not p.name.startswith("gather."):
            rdy_idx.rebuild_owner(kernel.ScopeKey(f"ready:{p.name}"), actor=_CLI, updated_at=_T0)


def _run_audit_slice_subprocess(
    shared_root: Path,
    cursor_path: Path,
    *,
    items_limit: int = 8,
    ops_limit: int = 128,
    bytes_limit: int = 4 * 1024 * 1024,
    repair_projections: bool = True,
    max_slices: int = 1,
) -> dict[str, Any]:
    """Execute one or more audit slices in an isolated Python subprocess."""
    script = """
import json, sys, time
from datetime import datetime, timezone
from pathlib import Path
from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections import runner

shared_root = Path(sys.argv[1])
cursor_path = Path(sys.argv[2])
items_limit = int(sys.argv[3])
ops_limit = int(sys.argv[4])
bytes_limit = int(sys.argv[5])
repair_projections = sys.argv[6] == "1"
max_slices = int(sys.argv[7])

durable = storage.DurableStore()
store = project.ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)
ident = store.reader.read_project_identity()
actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=kernel.MachineName("gpu-01"))
ctx = runner.RunnerContext(
    project_id=ident.project_id,
    layout=store.layout,
    local_machine_name=kernel.MachineName("gpu-01"),
    store=store,
    reader=store.reader,
    now_utc=lambda: datetime(2026, 12, 24, 15, 0, 0, tzinfo=timezone.utc),
    locks=store.locks.hierarchy,
)
coord = runner.FullAuditCoordinator(cursor_path=cursor_path, durable=durable)
slices = []
for _ in range(max_slices):
    budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=ops_limit,
            bytes_limit=bytes_limit,
            soft_deadline_ms=5_000,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=time.monotonic_ns,
    )
    report = coord.advance(ctx, budget, actor=actor, repair_projections=repair_projections)
    snap = budget.snapshot()
    slices.append({
        "audit_id": report.audit_id,
        "outcome": report.outcome,
        "healthy": report.healthy,
        "incomplete": report.incomplete,
        "current_phase": report.current_phase,
        "phases_completed": list(report.phases_completed),
        "coverage_state": report.coverage.state.value,
        "coverage_reason": None if report.coverage.reason is None else report.coverage.reason.code,
        "blocked_count": report.blocked_count,
        "next_cursor_present": report.next_cursor is not None,
        "cursor_file_exists": cursor_path.exists(),
        "budget": {
            "items_used": snap.items_consumed,
            "items_limit": items_limit,
            "operations_used": snap.operations_consumed,
            "operations_limit": ops_limit,
            "bytes_used": snap.bytes_consumed,
            "bytes_limit": bytes_limit,
        },
    })
    if not report.incomplete:
        break
print(json.dumps(slices))
"""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(shared_root),
            str(cursor_path),
            str(items_limit),
            str(ops_limit),
            str(bytes_limit),
            "1" if repair_projections else "0",
            str(max_slices),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return {"slices": json.loads(proc.stdout)}


def _run_cli(
    argv: list[str],
    *,
    runtime_root: Path,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    sout = io.StringIO()
    serr = io.StringIO()
    rc = entry_cli.main(
        argv,
        runtime_root=runtime_root,
        stdin=io.StringIO(""),
        stdout=sout,
        stderr=serr,
        cwd=cwd,
        env=env or {},
    )
    raw = sout.getvalue().strip()
    assert raw, f"Expected JSON stdout for {argv!r}; rc={rc}, stderr={serr.getvalue()!r}"
    return rc, json.loads(raw)


def _enqueue_submission_obl(
    obl_store: project.ObligationStore,
    obl_id: str,
    *,
    target_id: str = "sub-1",
    phase: str = "init",
    cursor: dict[str, Any] | None = None,
    due_at: datetime = _T0,
) -> project.ObligationRecord:
    out = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId(obl_id),
        obligation_kind="submission_finalize",
        target_id=target_id,
        tx_id=kernel.TxId(f"tx-enq-{obl_id}"),
        actor=_CLI,
        phase=phase,
        cursor={} if cursor is None else cursor,
        due_at=due_at,
        created_at=_T0,
    )
    assert out.status == "committed" and out.record is not None
    return out.record


def _wl_result(
    rec: project.ObligationRecord,
    *,
    status: str = "waiting",
    completed: bool = False,
    next_phase: str | None = None,
    next_cursor: dict[str, Any] | None = None,
    progress_scope: runner.ProgressScope = runner.ProgressScope.NONE,
    wait_scope: runner.WaitScope = runner.WaitScope.NONE,
    items_processed: int = 0,
    idle_blocking: bool = True,
    retry_after_seconds: int | None = None,
    retirement_proof: dict[str, Any] | None = None,
) -> WorkloadStepResult:
    return WorkloadStepResult(
        obligation_id=rec.obligation_id,
        obligation_kind="submission_finalize",
        status=status,  # type: ignore[arg-type]
        progress_scope=progress_scope,
        wait_scope=wait_scope,
        completed=completed,
        next_phase=rec.phase if next_phase is None else next_phase,
        next_cursor=dict(rec.cursor) if next_cursor is None else next_cursor,
        items_processed=items_processed,
        idle_blocking=idle_blocking,
        retry_after_seconds=retry_after_seconds,
        retirement_proof=retirement_proof,
    )


# ---------------------------------------------------------------------------
# 1. Multi-process independent advancement & WorkBudget accounting (N05, N06, D01)
# ---------------------------------------------------------------------------


def test_multiprocess_audit_advances_from_persisted_cursor_to_verified(tmp_path: Path) -> None:
    store, _ctx, _obl, _elig = _make_project(tmp_path)
    for i in range(1, 5):
        _put_task(store, _task_id(i), phase="queued", queue_rank=i)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 4))
    _rebuild_all_projections(store)

    cursor_path = store.layout.obligations_dir / "full_audit_cursor.json"
    all_slices: list[dict[str, Any]] = []

    # Process 1: advance exactly one tight slice; must persist cursor on disk.
    p1 = _run_audit_slice_subprocess(store.layout.shared_root, cursor_path, items_limit=2, ops_limit=64, max_slices=1)
    first = p1["slices"][0]
    all_slices.append(first)
    assert first["incomplete"] is True
    assert first["outcome"] == "partial"
    assert first["healthy"] is False
    assert first["next_cursor_present"] is True
    assert first["cursor_file_exists"] is True

    # Process 2: advance one more slice purely from persisted cursor file.
    p2 = _run_audit_slice_subprocess(store.layout.shared_root, cursor_path, items_limit=2, ops_limit=64, max_slices=1)
    second = p2["slices"][0]
    all_slices.append(second)
    assert second["audit_id"] == first["audit_id"]

    # Process 3: drain remaining slices to convergence.
    if second["incomplete"]:
        p3 = _run_audit_slice_subprocess(
            store.layout.shared_root, cursor_path, items_limit=4, ops_limit=128, max_slices=64
        )
        all_slices.extend(p3["slices"])

    for s in all_slices:
        assert s["audit_id"] == first["audit_id"]
        b = s["budget"]
        assert 0 <= b["items_used"] <= b["items_limit"]
        assert 0 <= b["operations_used"] <= b["operations_limit"]
        assert 0 <= b["bytes_used"] <= b["bytes_limit"]

    final = all_slices[-1]
    assert final["incomplete"] is False
    assert final["healthy"] is True
    assert final["outcome"] == "completed"
    assert final["coverage_state"] == "verified"
    assert final["blocked_count"] == 0
    assert final["next_cursor_present"] is False
    assert final["cursor_file_exists"] is False
    assert not cursor_path.exists()


def test_parent_work_budget_not_reset_across_audit_repair_delegation(tmp_path: Path) -> None:
    store, _ctx, _obl, _elig = _make_project(tmp_path)
    tid = _task_id(20)
    _put_task(store, tid, phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 1))
    _rebuild_all_projections(store)

    # Mark the obs shard dirty via scope fence so audit delegates to the resumable rebuild path.
    obs_shard = project.observation_shard_scope_key(tid).value.split(":")[1]
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            tx_id=kernel.TxId("tx-dirty-obs-parent-budget"),
            touches=(
                project.ScopeTouch(
                    scope_key=kernel.ScopeKey(f"obs:{obs_shard}"),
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

    # 1. Exhaustion test: tight parent budget stops delegated work without exceeding limits.
    tight_parent = _budget(items=2, ops=16, bytes_limit=4 * 1024 * 1024)
    tight_res = admin_ops.audit_repair_project(
        store.layout.shared_root,
        machine_name=_MACHINE,
        max_work_items=8,
        budget=tight_parent,
        actor=_CLI,
        require_class_a_for_multiwriter=False,
    )
    tight_snap = tight_parent.snapshot()
    assert tight_res["complete"] is False
    assert tight_res["outcome"] == "partial"
    assert tight_res["budget"]["items_limit"] == tight_parent.policy.items_limit
    assert tight_snap.items_consumed <= tight_parent.policy.items_limit
    assert tight_snap.operations_consumed <= tight_parent.policy.operations_limit
    assert tight_snap.exhaustion_reason is not None

    # 2. Exact conservation test: parent_budget accumulates all delegated sub-budget work without reset.
    parent_budget = _budget(items=256, ops=4096, bytes_limit=16 * 1024 * 1024)
    before = parent_budget.snapshot()
    prev_parent = before
    saw_positive_delta = False

    res: dict[str, Any] | None = None
    for _ in range(32):
        res = admin_ops.audit_repair_project(
            store.layout.shared_root,
            machine_name=_MACHINE,
            max_work_items=8,
            budget=parent_budget,
            actor=_CLI,
            require_class_a_for_multiwriter=False,
        )
        cur_parent = parent_budget.snapshot()
        assert res["budget"]["items_limit"] <= parent_budget.policy.items_limit
        assert res["budget"]["items_used"] <= res["budget"]["items_limit"]
        # Parent budget must be strictly monotonic and match or exceed child-reported usage.
        assert cur_parent.items_consumed >= prev_parent.items_consumed
        assert cur_parent.operations_consumed >= prev_parent.operations_consumed
        assert cur_parent.bytes_consumed >= prev_parent.bytes_consumed
        # When `max_work_items` < parent remaining, `audit_repair_project` creates a sub_budget
        # whose snapshot reports the same parent-backed counters on that slice.
        assert cur_parent.items_consumed - prev_parent.items_consumed == res["budget"]["items_used"]
        assert cur_parent.operations_consumed - prev_parent.operations_consumed == res["budget"]["operations_used"]
        assert cur_parent.bytes_consumed - prev_parent.bytes_consumed == res["budget"]["bytes_used"]
        if cur_parent.bytes_consumed > prev_parent.bytes_consumed:
            saw_positive_delta = True
        prev_parent = cur_parent
        if res["complete"]:
            break
    after = parent_budget.snapshot()

    assert res is not None and res["complete"] is True
    assert saw_positive_delta
    assert after.items_consumed > before.items_consumed
    assert after.operations_consumed > before.operations_consumed
    assert after.bytes_consumed > before.bytes_consumed
    assert after.items_consumed <= parent_budget.policy.items_limit
    assert after.operations_consumed <= parent_budget.policy.operations_limit
    assert after.bytes_consumed <= parent_budget.policy.bytes_limit


# ---------------------------------------------------------------------------
# 2. Directory mutation detection & crash mid-audit (N06)
# ---------------------------------------------------------------------------


def test_dir_mutation_between_slices_detected_in_final_verification(tmp_path: Path) -> None:
    store, ctx, _obl, _elig = _make_project(tmp_path)
    for i in range(1, 5):
        _put_task(store, _task_id(100 + i), phase="queued", queue_rank=i)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 4))
    _rebuild_all_projections(store)

    cursor_path = store.layout.obligations_dir / "dir_mut_cursor.json"
    coord = runner.FullAuditCoordinator(cursor_path=cursor_path)

    # Advance until tasks phase has begun (directory stamp recorded) but audit is still incomplete.
    mutated = False
    last_report: runner.AuditReport | None = None
    for _ in range(120):
        rep = coord.advance(ctx, _budget(items=1, ops=32), actor=_CLI, repair_projections=True)
        last_report = rep
        if not mutated and rep.incomplete and "tasks" in rep.phases_completed:
            _put_task(store, _task_id(199), phase="queued", queue_rank=5)
            mutated = True
        if not rep.incomplete:
            break

    assert mutated, "Expected to mutate tasks directory while tasks phase was active"
    assert last_report is not None and not last_report.incomplete
    assert tuple(last_report.phases_completed) == runner.audit.FULL_AUDIT_PHASE_ORDER
    assert last_report.healthy is False
    assert last_report.coverage.state is not cov.CoverageState.VERIFIED
    assert last_report.coverage.reason is not None
    assert last_report.coverage.reason.code == "vector_changed"

    # After aligning metadata and running a fresh audit, it converges cleanly to verified.
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 5))
    _rebuild_all_projections(store)
    fresh_coord = runner.FullAuditCoordinator(cursor_path=cursor_path)
    final_rep: runner.AuditReport | None = None
    for _ in range(120):
        final_rep = fresh_coord.advance(ctx, _budget(items=8, ops=256), actor=_CLI, repair_projections=True)
        if not final_rep.incomplete:
            break

    assert final_rep is not None
    assert not final_rep.incomplete
    assert final_rep.healthy is True
    assert final_rep.outcome == "completed"
    assert final_rep.coverage.state is cov.CoverageState.VERIFIED
    assert not cursor_path.exists()


def test_crash_mid_projection_rebuild_resumes_from_persisted_rb_cursor(tmp_path: Path) -> None:
    store, ctx, _obl, _elig = _make_project(tmp_path)
    for i in range(1, 7):
        _put_task(store, _task_id(200 + i), phase="queued", queue_rank=i)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 6))
    _rebuild_all_projections(store)

    # Bump an observation shard fence dirty so the projections phase triggers a resumable rebuild.
    obs_shard = project.observation_shard_scope_key(_task_id(201)).value.split(":")[1]
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            tx_id=kernel.TxId("tx-dirty-obs-crash-rb"),
            touches=(
                project.ScopeTouch(
                    scope_key=kernel.ScopeKey(f"obs:{obs_shard}"),
                    entity_kind="task",
                    subject_id=_task_id(201).value,
                    min_source_rev=1,
                    op_kind="upsert",
                ),
            ),
            updated_at=_T0_STR,
        ),
        actor=_CLI,
    )

    cursor_path = store.layout.obligations_dir / "crash_rb_cursor.json"
    coord = runner.FullAuditCoordinator(cursor_path=cursor_path)
    saw_rb_cursor = False
    crashed_audit_id: str | None = None
    crashed_rb: dict[str, Any] | None = None
    for _ in range(300):
        # Advance with ops=20 (>= MIN_REBUILD_STEP_OPS) so the delegated rebuild yields mid-shard with a nested `rb` cursor.
        rep = coord.advance(
            ctx, _budget(items=16, ops=20, bytes_limit=4 * 1024 * 1024), actor=_CLI, repair_projections=True
        )
        if cursor_path.exists():
            raw = json.loads(cursor_path.read_text(encoding="utf-8"))
            if "rb" in raw.get("inner_meta", {}):
                saw_rb_cursor = True
                crashed_audit_id = raw["audit_id"]
                crashed_rb = dict(raw["inner_meta"]["rb"])
                # Simulate crash by dropping in-memory coordinator right here.
                break
        if not rep.incomplete:
            break

    assert saw_rb_cursor, "Expected nested 'rb' rebuild cursor to be persisted on disk"
    assert crashed_audit_id is not None and crashed_rb is not None
    assert cursor_path.exists()
    # Resume with one slice first to confirm it continues the exact crashed candidate/rb cursor.
    resumed_step = _run_audit_slice_subprocess(
        store.layout.shared_root,
        cursor_path,
        items_limit=8,
        ops_limit=256,
        repair_projections=True,
        max_slices=1,
    )
    first_resumed = resumed_step["slices"][0]
    assert first_resumed["audit_id"] == crashed_audit_id
    if first_resumed["incomplete"] and cursor_path.exists():
        after_raw = json.loads(cursor_path.read_text(encoding="utf-8"))
        after_rb = after_raw.get("inner_meta", {}).get("rb")
        if (
            after_rb is not None
            and after_rb["kind"] == crashed_rb["kind"]
            and after_rb["target"] == crashed_rb["target"]
        ):
            assert after_rb["cur"] != crashed_rb["cur"], "Expected nested rb cursor to advance on resume"
    resumed_slices = list(resumed_step["slices"])
    if first_resumed["incomplete"]:
        tail = _run_audit_slice_subprocess(
            store.layout.shared_root,
            cursor_path,
            items_limit=8,
            ops_limit=256,
            repair_projections=True,
            max_slices=100,
        )
        resumed_slices.extend(tail["slices"])
    assert all(s["audit_id"] == crashed_audit_id for s in resumed_slices)
    final = resumed_slices[-1]
    assert final["incomplete"] is False
    assert final["healthy"] is True
    assert final["outcome"] == "completed"
    assert final["coverage_state"] == "verified"
    assert not cursor_path.exists()


def test_cow_dir_node_checkpoint_resume_small_large_and_tampered_bounds(tmp_path: Path) -> None:
    store, _ctx, _obl, _elig = _make_project(tmp_path)
    cow = cow_pages.CowPageStore(
        base_dir=store.layout.indexes_dir / "observation" / "shards" / "00",
        project_id=_PROJECT_ID,
        domain="observation",
        scope_key=kernel.ScopeKey("obs:00"),
        storage=storage.DurableStore(),
    )
    builder = cow_pages.CowCandidateBuilder(cow)
    inc = f"obs-00-{'c' * 24}"

    def _build_4_page_state(tag: str) -> cow_pages.CowCandidateState:
        st = builder.begin(
            incarnation=inc,
            target_rev=1,
            source_evidence_digest=_digest(tag),
            source_scope_rev=1,
        )
        for i in range(4):
            step = builder.append_page(
                st,
                entries=[{"k": f"k{i:02d}"}],
                min_key=[f"k{i:02d}"],
                max_key=[f"k{i:02d}"],
            )
            assert step.committed
            st = step.state
        return st

    # 1. Small-to-large resume: prior slice wrote dir_node(chunk=1), resumed slice calls with chunk=4.
    st_sl = _build_4_page_state("small-to-large")
    d0_sl_rel = cow_pages.candidate_dir_node_rel(st_sl.candidate_gen, 0, st_sl.target_rev)
    p0_sl_rel = cow_pages.candidate_page_rel(st_sl.candidate_gen, 0, st_sl.target_rev)
    p0_sl_env = cow.read_page(p0_sl_rel)
    cow.write_dir_node(
        incarnation=inc,
        dir_rev=st_sl.target_rev,
        dir_index=0,
        page_refs=[
            cow_pages.CowPageRef(
                p0_sl_rel,
                p0_sl_env.page_rev,
                p0_sl_env.min_key,
                p0_sl_env.max_key,
                p0_sl_env.entry_count,
                p0_sl_env.content_digest,
            )
        ],
        rel_path=d0_sl_rel,
    )
    fin_sl = builder.finalize_manifest(st_sl, checkpoint_refs=4)
    assert fin_sl.committed and fin_sl.state.is_finalized
    assert fin_sl.state.pages_checkpointed == 4

    # 2. Large-to-small resume: prior slice wrote dir_node(chunk=4), resumed slice calls with chunk=1.
    st_ls = _build_4_page_state("large-to-small")
    d0_ls_rel = cow_pages.candidate_dir_node_rel(st_ls.candidate_gen, 0, st_ls.target_rev)
    all_refs = []
    for i in range(4):
        prel = cow_pages.candidate_page_rel(st_ls.candidate_gen, i, st_ls.target_rev)
        penv = cow.read_page(prel)
        all_refs.append(
            cow_pages.CowPageRef(prel, penv.page_rev, penv.min_key, penv.max_key, penv.entry_count, penv.content_digest)
        )
    cow.write_dir_node(
        incarnation=inc,
        dir_rev=st_ls.target_rev,
        dir_index=0,
        page_refs=all_refs,
        rel_path=d0_ls_rel,
    )
    fin_ls = builder.finalize_manifest(st_ls, checkpoint_refs=1)
    assert fin_ls.committed and fin_ls.state.is_finalized
    assert fin_ls.state.pages_checkpointed == 4
    assert fin_ls.state.dirs_written == 1

    # 3. Tampered/mismatched dir_node fails closed with cow_candidate_artifact_mismatch.
    st_bad = _build_4_page_state("tampered-bounds")
    d0_bad_rel = cow_pages.candidate_dir_node_rel(st_bad.candidate_gen, 0, st_bad.target_rev)
    p1_bad_rel = cow_pages.candidate_page_rel(st_bad.candidate_gen, 1, st_bad.target_rev)
    p1_bad_env = cow.read_page(p1_bad_rel)
    cow.write_dir_node(
        incarnation=inc,
        dir_rev=st_bad.target_rev,
        dir_index=0,
        # Starts at page 1 instead of page 0 -> not a valid prefix!
        page_refs=[
            cow_pages.CowPageRef(
                p1_bad_rel,
                p1_bad_env.page_rev,
                p1_bad_env.min_key,
                p1_bad_env.max_key,
                p1_bad_env.entry_count,
                p1_bad_env.content_digest,
            )
        ],
        rel_path=d0_bad_rel,
    )
    with pytest.raises(cov.ProjectionUnavailableError) as exc_info:
        builder.finalize_manifest(st_bad, checkpoint_refs=2)
    assert exc_info.value.code == "cow_candidate_artifact_mismatch"

    # 4. Exact prefix page_refs, but tampered entry_count (with recomputed content_digest) fails closed.
    st_bad_meta = _build_4_page_state("tampered-entry-count")
    d0_meta_rel = cow_pages.candidate_dir_node_rel(st_bad_meta.candidate_gen, 0, st_bad_meta.target_rev)
    p0_meta_rel = cow_pages.candidate_page_rel(st_bad_meta.candidate_gen, 0, st_bad_meta.target_rev)
    p0_meta_env = cow.read_page(p0_meta_rel)
    cow.write_dir_node(
        incarnation=inc,
        dir_rev=st_bad_meta.target_rev,
        dir_index=0,
        page_refs=[
            cow_pages.CowPageRef(
                p0_meta_rel,
                p0_meta_env.page_rev,
                p0_meta_env.min_key,
                p0_meta_env.max_key,
                p0_meta_env.entry_count,
                p0_meta_env.content_digest,
            )
        ],
        rel_path=d0_meta_rel,
    )
    d0_meta_path = cow._base_dir / d0_meta_rel
    tampered_node = json.loads(d0_meta_path.read_text(encoding="utf-8"))
    tampered_node["entry_count"] = int(tampered_node["entry_count"]) + 1
    tampered_node["content_digest"] = cow_pages._digest_of(tampered_node, cow_pages._DIR_KEYS)
    d0_meta_path.write_bytes(
        cow._codec.encode_canonical_bytes(
            tampered_node, max_bytes=cow_pages.COW_PAGE_MAX_BYTES, record_type="cow_dir_node"
        )
    )
    with pytest.raises(cov.ProjectionUnavailableError) as exc_meta:
        builder.finalize_manifest(st_bad_meta, checkpoint_refs=2)
    assert exc_meta.value.code == "cow_candidate_artifact_mismatch"


# ---------------------------------------------------------------------------
# 3. Large outbox continuation & unified retry backoff (N05, D16)
# ---------------------------------------------------------------------------


def test_multi_page_outbox_continuation_converges_under_tight_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, _elig = _make_project(tmp_path)
    total_obls = project.OBLIGATION_OUTBOX_PAGE_MAX_ITEMS + 6  # 70 -> >= 2 outbox pages
    obl_ids = [f"obl-page-{i:03d}" for i in range(total_obls)]
    for i, oid in enumerate(obl_ids):
        _enqueue_submission_obl(obl_store, oid, target_id=f"sub-{i:03d}", phase="init")

    page_refs = obl_store.read_obligation_outbox_page_refs(ensure_durable=True)
    assert len(page_refs) >= 2, f"Expected multi-page outbox (>=2 pages), got {len(page_refs)}"
    page0_items = {slot.obligation_id.value for slot in obl_store.read_obligation_outbox_page(page_refs[0].ref).items}
    page1_items = {slot.obligation_id.value for slot in obl_store.read_obligation_outbox_page(page_refs[1].ref).items}
    progressed_ids: set[str] = set()

    def _step_handler(
        _ctx: runner.RunnerContext,
        rec: project.ObligationRecord,
        _b: runner.WorkBudget,
        **_kw: Any,
    ) -> WorkloadStepResult:
        progressed_ids.add(rec.obligation_id.value)
        if rec.phase == "init":
            return _wl_result(
                rec,
                status="progress",
                progress_scope=runner.ProgressScope.SHARED,
                wait_scope=runner.WaitScope.NONE,
                next_phase="finalizing",
                next_cursor={"step": 1},
                items_processed=1,
            )
        return _wl_result(
            rec,
            status="completed",
            completed=True,
            progress_scope=runner.ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=runner.WaitScope.NONE,
            next_phase="done",
            next_cursor={},
            items_processed=1,
            retirement_proof={"verified": True},
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _step_handler)
    eng = runner.ObligationRunner()

    slices = 0
    for _ in range(300):
        b = _budget(items=4, ops=256)
        rep = eng.advance_step(ctx, b, actor=_CLI)
        snap = b.snapshot()
        assert snap.items_consumed <= b.policy.items_limit
        assert snap.operations_consumed <= b.policy.operations_limit
        slices += 1
        active_left = sum(
            1
            for oid in obl_ids
            if (r := obl_store.read_obligation_item(kernel.OperationId(oid), ensure_durable=True)) is not None
            and r.state in ("PENDING", "RUNNING", "WAITING")
        )
        if active_left == 0:
            assert rep.tail_proof.more is False or rep.items_processed == 0
            break

    assert slices >= 2, "Expected bounded continuation across multiple slices"
    assert progressed_ids & page0_items, "Expected obligations on page 0 to advance"
    assert progressed_ids & page1_items, "Expected obligations on page 1 to advance (no page-0 starvation)"
    for oid in obl_ids:
        rec = obl_store.read_obligation_item(kernel.OperationId(oid), ensure_durable=True)
        assert rec is not None
        assert rec.state in ("COMPLETED", "RETIRED"), f"{oid} stuck in {rec.state}"


def test_d16_deterministic_retry_backoff_cross_process_and_dispersion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = """
import json
from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.projections.runner import engine
oid = kernel.OperationId("obl-d16-cross-host")
rev = kernel.Revision(4)
print(json.dumps({
    "same": engine.compute_shared_retry_delay(3, oid, rev),
    "rev5": engine.compute_shared_retry_delay(3, oid, kernel.Revision(5)),
    "dispersed": [
        engine.compute_shared_retry_delay(3, kernel.OperationId(f"obl-d16-{i}"), rev)
        for i in range(16)
    ],
}))
"""
    r1 = json.loads(subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True).stdout)
    r2 = json.loads(subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True).stdout)

    # Identical (obligation_id, progress_rev) yields identical delay across independent processes.
    assert r1["same"] == r2["same"]
    base = 8.0  # 1.0 * 2**3
    assert 0.8 * base <= r1["same"] <= base
    assert 0.8 * base <= r1["rev5"] <= base
    assert r1["same"] != r1["rev5"]

    # Different obligation IDs disperse across [0.8 * base, base].
    dispersed = r1["dispersed"]
    assert all(0.8 * base <= d <= base for d in dispersed)
    assert len(set(dispersed)) >= 8

    # Two distinct machines/hosts advancing identical (obligation_id, progress_rev) persist identical next_due_at.
    store_a, ctx_a, obl_a, _ = _make_project(tmp_path / "host_a")
    store_b, ctx_b, obl_b, _ = _make_project(tmp_path / "host_b")
    machine_b = kernel.MachineName("gpu-02")
    store_b.register_machine(
        project.RegisterMachineRequest(
            machine_name=machine_b,
            runtime_id=kernel.RuntimeId("b" * 64),
            shared_root=store_b.layout.shared_root,
            host_id=kernel.HostId("host-b"),
            now_utc=_T0,
        ),
        actor=_CLI,
    )
    cli_b = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine_b)
    ctx_b = runner.RunnerContext(
        project_id=ctx_b.project_id,
        layout=ctx_b.layout,
        local_machine_name=machine_b,
        store=ctx_b.store,
        reader=ctx_b.reader,
        now_utc=lambda: _T0,
        locks=ctx_b.locks,
    )
    _enqueue_submission_obl(obl_a, "obl-dual-host")
    _enqueue_submission_obl(obl_b, "obl-dual-host")

    def _wait_shared(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec, status="waiting", progress_scope=runner.ProgressScope.NONE, wait_scope=runner.WaitScope.SHARED
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _wait_shared)
    before_a = obl_a.read_obligation_item(kernel.OperationId("obl-dual-host"), ensure_durable=True)
    assert before_a is not None
    before_due_at = before_a.due_at
    rep_a = runner.ObligationRunner().advance_step(ctx_a, _budget(), actor=_CLI)
    rep_b = runner.ObligationRunner().advance_step(ctx_b, _budget(), actor=cli_b)
    assert rep_a.next_due_at is not None
    assert rep_a.next_due_at == rep_b.next_due_at
    rec_a = obl_a.read_obligation_item(kernel.OperationId("obl-dual-host"), ensure_durable=True)
    rec_b = obl_b.read_obligation_item(kernel.OperationId("obl-dual-host"), ensure_durable=True)
    assert rec_a is not None and rec_b is not None
    assert rec_a.due_at != before_due_at
    assert rec_a.due_at == rep_a.next_due_at == rec_b.due_at
    assert store_a is not None


def test_d16_retry_count_progress_reset_and_non_shared_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, elig_store = _make_project(tmp_path, with_eligibility=True)
    assert elig_store is not None
    oid = kernel.OperationId("obl-d16-seq")
    _enqueue_submission_obl(obl_store, oid.value, due_at=_T0)

    now_ref = [_T0]
    ctx = runner.RunnerContext(
        project_id=ctx.project_id,
        layout=ctx.layout,
        local_machine_name=ctx.local_machine_name,
        store=ctx.store,
        reader=ctx.reader,
        now_utc=lambda: now_ref[0],
        local_eligibility_path=ctx.local_eligibility_path,
        locks=ctx.locks,
    )

    spec: dict[str, Any] = {
        "progress": runner.ProgressScope.NONE,
        "wait": runner.WaitScope.SHARED,
        "idle_blocking": True,
    }
    dispatch_count = [0]

    def _fake(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        dispatch_count[0] += 1
        return _wl_result(
            rec,
            status="waiting",
            progress_scope=spec["progress"],
            wait_scope=spec["wait"],
            idle_blocking=spec["idle_blocking"],
            next_cursor=dict(rec.cursor),
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake)
    eng = runner.ObligationRunner()

    # 1. Shared failure increments retry_count.
    eng.advance_step(ctx, _budget(), actor=_CLI)
    assert dispatch_count[0] == 1
    rec = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert rec is not None and rec.retry_count == 1

    # 2. PEER_LOCAL (15s), LOCAL_BLOCKER (5s), BUDGET_EXHAUSTED, LOCK_CONTENDED do NOT increment retry_count.
    assert PEER_LOCAL_RETRY_SECONDS == 15.0
    assert LOCAL_BLOCKER_RETRY_SECONDS == 5.0
    prev_due_at = rec.due_at
    for expected_calls, (ws, idle_blk, expected_defer_s, updates_shared_due) in enumerate(
        (
            (runner.WaitScope.PEER_LOCAL, False, 15.0, True),
            (runner.WaitScope.LOCAL_BLOCKER, True, 5.0, True),
            (runner.WaitScope.BUDGET_EXHAUSTED, True, 1.0, False),
            (runner.WaitScope.LOCK_CONTENDED, True, 1.0, False),
        ),
        start=2,
    ):
        now_ref[0] = now_ref[0] + timedelta(seconds=120)
        spec.update(progress=runner.ProgressScope.NONE, wait=ws, idle_blocking=idle_blk)
        rep = eng.advance_step(ctx, _budget(), actor=_CLI)
        assert dispatch_count[0] == expected_calls, f"{ws} did not dispatch handler"
        rec = obl_store.read_obligation_item(oid, ensure_durable=True)
        assert rec is not None and rec.retry_count == 1, f"{ws} unexpectedly changed retry_count to {rec.retry_count}"
        assert rep.next_due_at is not None
        delta_s = (kernel.parse_utc_strict(rep.next_due_at) - now_ref[0]).total_seconds()
        assert delta_s == expected_defer_s, f"{ws}: expected {expected_defer_s}s deferral, got {delta_s}s"
        if updates_shared_due:
            assert rec.due_at == rep.next_due_at
            prev_due_at = rec.due_at
        else:
            # Skip-wait scopes do not rewrite shared due_at.
            assert rec.due_at == prev_due_at
        if ws in (runner.WaitScope.PEER_LOCAL, runner.WaitScope.LOCAL_BLOCKER):
            elig_view = elig_store.read_local_eligibility_view()
            active = elig_view.active_deferrals(now_ref[0])
            assert oid.value in active, f"Expected {ws} deferral recorded in LocalEligibilityStore"
            assert (active[oid.value] - now_ref[0]).total_seconds() == expected_defer_s

    # 3. Rollback / ProgressScope.NONE on shared retry does NOT reset retry_count (increments to 2).
    now_ref[0] = now_ref[0] + timedelta(seconds=120)
    spec.update(progress=runner.ProgressScope.NONE, wait=runner.WaitScope.SHARED, idle_blocking=True)
    eng.advance_step(ctx, _budget(), actor=_CLI)
    assert dispatch_count[0] == 6
    rec = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert rec is not None and rec.retry_count == 2

    # 4. Genuine shared progress resets retry_count back to 0.
    now_ref[0] = now_ref[0] + timedelta(seconds=120)
    spec.update(progress=runner.ProgressScope.SHARED, wait=runner.WaitScope.NONE, idle_blocking=True)
    eng.advance_step(ctx, _budget(), actor=_CLI)
    assert dispatch_count[0] == 7
    rec = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert rec is not None and rec.retry_count == 0


# ---------------------------------------------------------------------------
# 4. D01 CLI recovery loop end-to-end
# ---------------------------------------------------------------------------


def test_d01_cli_admin_repair_recovery_loop_and_strict_exit_codes(tmp_path: Path) -> None:
    store, _ctx, _obl, _elig = _make_project(tmp_path)
    for i in range(1, 5):
        _put_task(store, _task_id(300 + i), phase="queued", queue_rank=i)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 4))
    _rebuild_all_projections(store)

    # Start with a genuinely dirty observation shard so CLI repair must actually repair & converge.
    obs_shard = project.observation_shard_scope_key(_task_id(301)).value.split(":")[1]
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            tx_id=kernel.TxId("tx-dirty-cli-d01"),
            touches=(
                project.ScopeTouch(
                    scope_key=kernel.ScopeKey(f"obs:{obs_shard}"),
                    entity_kind="task",
                    subject_id=_task_id(301).value,
                    min_source_rev=1,
                    op_kind="upsert",
                ),
            ),
            updated_at=_T0_STR,
        ),
        actor=_CLI,
    )

    import tempfile

    from qqtools.plugins.qexp import machine as _m
    from qqtools.plugins.qexp.app.commands import setup_lifecycle

    with tempfile.TemporaryDirectory(prefix="qexp-d01-rt-", dir="/tmp") as rt_tmp:
        runtime_root = Path(rt_tmp) / "runtime"
        runtime_root.mkdir(parents=True, exist_ok=True)
        setup_lifecycle.init_agent_runtime(runtime_root, machine_name=_MACHINE.value)
        mpaths = _m.MachinePaths.resolve(runtime_root)
        mident = _m.MachineIdentity(mpaths).load_readonly()
        assert mident is not None
        reg_cur = store.reader.read_machine_registration(_MACHINE, ensure_durable=True)
        assert reg_cur is not None
        _m.ProjectRegistry(mpaths).upsert_binding(
            _m.ProjectBinding(
                project_id=_PROJECT_ID,
                shared_root=str(store.layout.shared_root),
                machine_name=_MACHINE,
                enabled=True,
                binding_generation=reg_cur.registration_generation,
                runtime_id=mident.runtime_id,
                runtime_root=str(mpaths.root),
            ),
            blocking=True,
        )
        env = {"QEXP_MACHINE_NAME": _MACHINE.value}
        base_argv = ["-p", str(store.layout.shared_root), "admin", "repair", "--max-work-items", "8", "--json"]

        # First slice with --strict must exit 1 (partial).
        rc_strict_partial, partial_payload = _run_cli(
            [*base_argv, "--strict"],
            runtime_root=runtime_root,
            cwd=tmp_path,
            env=env,
        )
        assert rc_strict_partial == 1
        assert partial_payload["complete"] is False
        assert partial_payload["outcome"] == "partial"
        assert partial_payload["rerun_required"] is True
        assert partial_payload["next_cursor"] is not None
        assert partial_payload["scope"]["work_generation"].startswith("audit-")
        assert partial_payload["budget"]["items_used"] <= partial_payload["budget"]["items_limit"]

        # Continue recovery loop without --strict: partial slices exit 0, final exits 0.
        work_gen = partial_payload["scope"]["work_generation"]
        final_payload: dict[str, Any] | None = None
        partial_count = 0
        for _ in range(64):
            rc, payload = _run_cli(base_argv, runtime_root=runtime_root, cwd=tmp_path, env=env)
            assert rc == 0, f"Unexpected rc={rc}: {payload}"
            assert payload["scope"]["work_generation"] == work_gen
            assert isinstance(payload["budget"], dict)
            assert payload["budget"]["items_used"] <= payload["budget"]["items_limit"]
            if payload["complete"]:
                final_payload = payload
                break
            partial_count += 1
            assert payload["outcome"] == "partial"
            assert payload["rerun_required"] is True
            assert payload["next_cursor"] is not None

        assert partial_count >= 1, "Expected at least one non-strict partial slice exiting 0"
        assert final_payload is not None
        assert final_payload["complete"] is True
        assert final_payload["healthy"] is True
        assert final_payload["outcome"] == "completed"
        assert final_payload["rerun_required"] is False
        assert final_payload["next_cursor"] is None
        assert final_payload["coverage"]["state"] == "verified"

        # Run a fresh cycle with --strict on the final slice to verify exit 0 when completed & healthy.
        rc_final_strict = 1
        for _ in range(64):
            rc_final_strict, p_strict = _run_cli(
                [*base_argv, "--strict"],
                runtime_root=runtime_root,
                cwd=tmp_path,
                env=env,
            )
            if p_strict["complete"]:
                assert p_strict["healthy"] is True
                assert p_strict["outcome"] == "completed"
                break
            assert rc_final_strict == 1
        assert rc_final_strict == 0
