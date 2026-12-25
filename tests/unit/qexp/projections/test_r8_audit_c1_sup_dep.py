"""Regression tests for Round-8 findings T1-P1-1, T2-P0-1, and T2-P0-2."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.execution import errors as _exec_errors
from qqtools.plugins.qexp.execution import reconciliation as _recon
from qqtools.plugins.qexp.execution import supervisor as _sup
from qqtools.plugins.qexp.execution import termination as _tm
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage.cow_pages import CowCandidateBuilder, candidate_page_rel
from qqtools.plugins.qexp.projections.dependencies import index as _dep_index
from qqtools.plugins.qexp.projections.dependencies.index import (
    DependencyRebuildCursor,
    _read_overflow,
    _spill_meta_rel,
    _spill_page_rel,
)
from qqtools.plugins.qexp.storage.errors import StorageError

_UTC = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
_UTC_STR = "2026-12-25T00:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r8-c1")
_MACHINE_A = kernel.MachineName("m1")
_SUB_BYTES = 139_264
_PARENT_BYTES = 262_144


def _actor(
    name: str = "m1",
    *,
    principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT,
) -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=kernel.MachineName(name),
        capabilities=kernel.effective_capabilities(principal),
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _sub_budget(*, items: int = 64, ops: int = 256, nbytes: int = _SUB_BYTES) -> kernel.WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=max(items * 2, 128),
            operations_limit=max(ops * 2, 512),
            bytes_limit=_PARENT_BYTES,
            soft_deadline_ms=10_000,
            initial_batch_size=4,
        ),
        clock_ns=_clock,
    )
    return parent.sub_budget(
        items_limit=items,
        operations_limit=ops,
        bytes_limit=nbytes,
        soft_deadline_ms=5_000,
    )


def _setup_dep(tmp_path: Path):
    durable = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    actor = _actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    layout = store.layout
    locks = store.locks
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=durable, locks=locks)
    task_store = TaskCellStore(layout, storage=durable, locks=locks)
    ptx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    idx = _dep_index.DependencyIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        project_store=store,
    )
    return durable, store, task_store, ptx, fences, idx, actor


def _put_task(
    task_store: TaskCellStore,
    ptx: ProjectTx,
    task_id: kernel.TaskId,
) -> TaskAggregate:
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=None,
        phase="queued",
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_digest(task_id.value),
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE_A),
        scheduling=TaskSchedulingState(ready_generation=1, queue_rank=10),
        depends_on_task_ids=(),
        dependency_graph_rev=0,
        tx_decisions=project.TxDecisionTable(hot={}),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"tx-{task_id.value}-init"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_actor(principal=kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won"
    return agg


def _init_candidate(
    idx: _dep_index.DependencyIndex,
    store: project.ProjectStore,
    fences: project.ScopeFenceStore,
    shard_hex: str,
):
    scope = kernel.ScopeKey(f"dep:{shard_hex}")
    cow = idx._cow(scope)
    builder = CowCandidateBuilder(cow)
    live_graph = store.reader.read_dependency_graph(ensure_durable=True)
    assert live_graph is not None
    ev = fences.capture_scope_evidence((scope,), ensure_durable=True)[0]
    cand = builder.begin(
        incarnation=kernel.Incarnation(f"dep-{shard_hex}-r8test"),
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=ev.rev,
    )
    return cow, live_graph, ev, cand


def _write_spill_run(
    cow: _cov.CowPageStore,
    cand_gen: str,
    incarnation: str,
    target_rev: int,
    run_idx: int,
    pages: list[list[dict[str, str]]],
) -> None:
    for p_idx, rows in enumerate(pages):
        cow.write_page(
            incarnation=incarnation,
            page_rev=target_rev,
            page_index=p_idx,
            entries=rows,
            min_key=(rows[0]["p"], rows[0]["d"]),
            max_key=(rows[-1]["p"], rows[-1]["d"]),
            rel_path=_spill_page_rel(cand_gen, run_idx, p_idx),
            max_bytes=_cov.COW_PAGE_MAX_BYTES,
            budget=None,
        )
    meta_bytes = storage.canonical_json_bytes({"pages": len(pages)}, record_type="spill_meta")
    cow._write(_spill_meta_rel(cand_gen, run_idx), meta_bytes, budget=None)


def _pack_rows_to_target_bytes(rows: list[dict[str, str]], target_bytes: int = 54_000) -> list[dict[str, str]]:
    packed: list[dict[str, str]] = []
    for row in rows:
        cand = [*packed, row]
        if len(storage.canonical_json_bytes({"entries": cand})) > target_bytes:
            break
        packed = cand
    actual = len(storage.canonical_json_bytes({"entries": packed}))
    assert actual >= target_bytes - 200, f"Packed only {actual} bytes, expected >= {target_bytes - 200}"
    return packed


def _collect_emitted_map(
    cow: _cov.CowPageStore,
    cand: _cov.cow_pages.CowCandidateState,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p_idx in range(cand.pages_written):
        env = cow.read_page(candidate_page_rel(cand.candidate_gen, p_idx, cand.target_rev))
        for raw in env.entries:
            pid = str(raw["prereq_task_id"])
            ovf_rel = raw["overflow_page_rel"]
            ovf_dig = raw["overflow_page_digest"]
            if ovf_rel is not None:
                deps = [
                    tid.value
                    for tid in _read_overflow(cow, kernel.TaskId(pid), str(ovf_rel), kernel.Digest(str(ovf_dig)))
                ]
            else:
                deps = [str(d) for d in raw["dependent_task_ids"]]
            out[pid] = deps
    return out


# ---------------------------------------------------------------------------
# T1-P1-1: _exec_termination catches create_or_load_termination_decision errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        _exec_errors.EvidenceCorruptError("corrupt_term", "bad decision json"),
        StorageError("io_err", "unreadable termination dir"),
        OSError("EACCES permission denied"),
    ],
)
def test_t1_p1_1_exec_termination_catches_create_or_load_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    locks = storage.LockHierarchy()
    durable = storage.DurableStore()
    inst = kernel.InstanceId("b" * 32)
    diag = MagicMock()
    sup = _sup.AttemptSupervisor(
        machine_root=tmp_path / "rt",
        instance_id=inst,
        capabilities=(
            kernel.PrincipalCapabilities.OBSERVE
            | kernel.PrincipalCapabilities.MUTATE_CAPACITY
            | kernel.PrincipalCapabilities.SEND_SIGNAL
        ),
        responsibilities=MagicMock(),
        sync_sink=MagicMock(),
        diagnostics=diag,
        locks=locks,
        storage=durable,
        now_utc_fn=lambda: _UTC_STR,
    )

    def _boom(*_args, **_kwargs):
        raise exc

    monkeypatch.setattr(_tm, "create_or_load_termination_decision", _boom)

    tid = _task_id(1)
    act = _recon.CreateOrAdvanceTermination(
        project_id=_PROJECT_ID,
        binding_gen=kernel.Incarnation("bg-1"),
        acquisition_id=kernel.AcquisitionId("acq-1"),
        task_id=tid,
        attempt_id=kernel.AttemptId(tid, 1),
        fencing_token=kernel.FencingToken(1),
        cause="cancel",
        process_identity=None,
    )
    assert sup._exec_termination(act, allow_local=True) == 0
    assert any(c.args[0] == "termination_action_failed" for c in diag.record_fault.call_args_list)


def test_t1_p1_1_step_sync_and_reconcile_advances_cursor_past_corrupt_termination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    locks = storage.LockHierarchy()
    durable = storage.DurableStore()
    inst = kernel.InstanceId("b" * 32)
    diag = MagicMock()
    sup = _sup.AttemptSupervisor(
        machine_root=tmp_path / "rt",
        instance_id=inst,
        capabilities=(
            kernel.PrincipalCapabilities.OBSERVE
            | kernel.PrincipalCapabilities.MUTATE_CAPACITY
            | kernel.PrincipalCapabilities.SEND_SIGNAL
        ),
        responsibilities=MagicMock(),
        sync_sink=MagicMock(poll_results=lambda: ()),
        diagnostics=diag,
        locks=locks,
        storage=durable,
        now_utc_fn=lambda: _UTC_STR,
    )
    calls: list[str] = []

    def _fake_create(*_args, **kwargs):
        aid = kwargs["acquisition_id"].value
        calls.append(aid)
        if aid == "acq-bad":
            raise _exec_errors.EvidenceCorruptError("corrupt_term", "bad decision json")
        return None, False

    monkeypatch.setattr(_tm, "create_or_load_termination_decision", _fake_create)

    def _make_rec(acq_str: str, tid_seed: int):
        tid = _task_id(tid_seed)
        rec = MagicMock()
        rec.acquisition_id = kernel.AcquisitionId(acq_str)
        rec.state = _sup._S.TERMINATING
        rec.tier = "HOT"
        rec.identity.project_id = _PROJECT_ID
        rec.identity.binding_gen = kernel.Incarnation("bg-1")
        rec.identity.task_id = tid
        rec.identity.attempt_id = kernel.AttemptId(tid, 1)
        rec.identity.fencing_token = kernel.FencingToken(1)
        rec.send_gate.tx_id = None
        rec.execution.process_identity = None
        rec.execution.launch_claimant = None
        return rec

    r1 = _make_rec("acq-bad", 1)
    r2 = _make_rec("acq-good", 2)
    resp = MagicMock(
        poll_completed_transitions=lambda: (),
        iter_responsibilities=lambda: (r1, r2),
    )
    sup._responsibilities = resp
    sup._records[r1.acquisition_id] = r1
    sup._records[r2.acquisition_id] = r2

    def _fake_plan(rec, **_kwargs):
        return MagicMock(
            actions=(
                _recon.CreateOrAdvanceTermination(
                    project_id=rec.identity.project_id,
                    binding_gen=rec.identity.binding_gen,
                    acquisition_id=rec.acquisition_id,
                    task_id=rec.identity.task_id,
                    attempt_id=rec.identity.attempt_id,
                    fencing_token=rec.identity.fencing_token,
                    cause="cancel",
                    process_identity=None,
                ),
            )
        )

    monkeypatch.setattr(_recon, "plan_attempt_reconciliation", _fake_plan)

    budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=10,
            operations_limit=50,
            bytes_limit=1024 * 1024,
            soft_deadline_ms=5_000,
            initial_batch_size=4,
        ),
        clock_ns=lambda: 0,
    )
    sup.step_sync_and_reconcile(budget)
    assert calls == ["acq-bad", "acq-good"]
    assert any(c.args[0] == "termination_action_failed" for c in diag.record_fault.call_args_list)


# ---------------------------------------------------------------------------
# T2-P0-1: DependencyIndex merge with two ~50 KiB spill pages under sub_budget
# ---------------------------------------------------------------------------


def test_t2_p0_1_dependency_merge_large_spill_pages_under_sub_budget(tmp_path: Path) -> None:
    _durable, store, _task_store, _ptx, fences, idx, actor = _setup_dep(tmp_path)
    p = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p)
    cow, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)

    # Build two true ~54 KiB sorted spill pages (interleaved deps).
    left_all = [{"p": p.value, "d": _task_id(1000 + i * 2).value} for i in range(1600)]
    right_all = [{"p": p.value, "d": _task_id(1000 + i * 2 + 1).value} for i in range(1600)]
    left_rows = _pack_rows_to_target_bytes(left_all, target_bytes=54_000)
    right_rows = _pack_rows_to_target_bytes(right_all, target_bytes=54_000)
    assert len(left_rows) > 1000 and len(right_rows) > 1000

    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 0, [left_rows])
    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 1, [right_rows])

    cur: DependencyRebuildCursor | None = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="merge",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
        merge_head=0,
        merge_tail=2,
    )

    for _ in range(80):
        res = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(), cursor=cur)
        assert res.status == "in_progress", f"Unexpected status {res.status} ({res.exhausted_reason})"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "emit_pages":
            break
    else:
        pytest.fail("DependencyIndex merge did not advance to emit_pages within 80 steps")

    assert cur is not None
    out_pages = idx._read_spill_meta(cow, cand.candidate_gen, 2, budget=None)
    assert out_pages >= 4
    merged_pairs: list[tuple[str, str]] = []
    for p_idx in range(out_pages):
        env = cow.read_page(_spill_page_rel(cand.candidate_gen, 2, p_idx))
        for e in env.entries:
            merged_pairs.append((str(e["p"]), str(e["d"])))

    expected = sorted({(r["p"], r["d"]) for r in left_rows + right_rows})
    assert merged_pairs == expected


def test_t2_p0_1_dependency_merge_tight_budget_caps_below_256_rows(tmp_path: Path) -> None:
    _durable, store, _task_store, _ptx, fences, idx, actor = _setup_dep(tmp_path)
    p = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p)
    cow, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)

    # Two ~54 KiB pages under 125_000 B sub_budget leave < 12 KiB (< 256 rows) for output packing.
    left_all = [{"p": p.value, "d": _task_id(10_000 + i * 2).value} for i in range(1600)]
    right_all = [{"p": p.value, "d": _task_id(10_000 + i * 2 + 1).value} for i in range(1600)]
    left_rows = _pack_rows_to_target_bytes(left_all, target_bytes=54_000)
    right_rows = _pack_rows_to_target_bytes(right_all, target_bytes=54_000)
    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 0, [left_rows])
    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 1, [right_rows])

    cur: DependencyRebuildCursor | None = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="merge",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
        merge_head=0,
        merge_tail=2,
    )
    for _ in range(150):
        res = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(nbytes=125_000), cursor=cur)
        assert res.status == "in_progress", f"Unexpected status {res.status} ({res.exhausted_reason})"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "emit_pages":
            break
    else:
        pytest.fail("DependencyIndex tight-budget merge did not finish within 150 steps")

    assert cur is not None
    out_pages = idx._read_spill_meta(cow, cand.candidate_gen, 2, budget=None)
    assert out_pages >= 8
    merged_pairs: list[tuple[str, str]] = []
    for p_idx in range(out_pages):
        env = cow.read_page(_spill_page_rel(cand.candidate_gen, 2, p_idx))
        for e in env.entries:
            merged_pairs.append((str(e["p"]), str(e["d"])))
    expected = sorted({(r["p"], r["d"]) for r in left_rows + right_rows})
    assert merged_pairs == expected


# ---------------------------------------------------------------------------
# T2-P0-2: DependencyIndex emit_pages (inline & overflow) under sub_budget
# ---------------------------------------------------------------------------


def test_t2_p0_2_dependency_emit_pages_inline_under_sub_budget(tmp_path: Path) -> None:
    _durable, store, task_store, ptx, fences, idx, actor = _setup_dep(tmp_path)
    # Use a fixed shard by finding prereqs that hash into shard 00.
    shard_hex = "00"
    prereqs: list[kernel.TaskId] = []
    seed = 1
    while len(prereqs) < 2400:
        tid = _task_id(seed)
        seed += 1
        if _dep_index.dependency_shard_hex(tid) == shard_hex:
            prereqs.append(tid)
    # Create task records for first few prereqs only (missing tasks read as rev=0, keeping test fast).
    for tid in prereqs[:5]:
        _put_task(task_store, ptx, tid)

    dep_a = _task_id(90_001)
    dep_b = _task_id(90_002)
    rows_p0 = _pack_rows_to_target_bytes(
        sorted(
            [{"p": p.value, "d": dep_a.value} for p in prereqs[:800]]
            + [{"p": p.value, "d": dep_b.value} for p in prereqs[:800]],
            key=lambda r: (r["p"], r["d"]),
        ),
        target_bytes=54_000,
    )
    rows_p1 = _pack_rows_to_target_bytes(
        sorted(
            [{"p": p.value, "d": dep_a.value} for p in prereqs[800:]],
            key=lambda r: (r["p"], r["d"]),
        ),
        target_bytes=54_000,
    )
    # Ensure p0 and p1 are strictly sorted across the boundary.
    assert (rows_p0[-1]["p"], rows_p0[-1]["d"]) < (rows_p1[0]["p"], rows_p1[0]["d"])
    expected_map: dict[str, set[str]] = {}
    for row in rows_p0 + rows_p1:
        expected_map.setdefault(row["p"], set()).add(row["d"])
    assert len(expected_map) > 500

    cow, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)
    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 0, [rows_p0, rows_p1])

    cur: DependencyRebuildCursor | None = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="emit_pages",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
        merge_head=0,
        merge_tail=1,
    )

    for _ in range(150):
        res = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(), cursor=cur)
        assert res.status == "in_progress", f"Unexpected status {res.status} ({res.exhausted_reason})"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "finalize":
            break
    else:
        pytest.fail("DependencyIndex inline emit_pages did not reach finalize within 150 steps")

    assert cur is not None
    assert cur.entry_count == len(expected_map)
    emitted = _collect_emitted_map(cow, cur.candidate)
    assert emitted == {k: sorted(v) for k, v in expected_map.items()}


def test_t2_p0_2_dependency_emit_pages_overflow_under_sub_budget(tmp_path: Path) -> None:
    _durable, store, task_store, ptx, fences, idx, actor = _setup_dep(tmp_path)
    p1 = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p1)
    # Find a second prereq P2 > P1 in the same shard so P1 spans two ~54 KiB pages and P2 sits on page 2.
    seed = 2
    while True:
        cand_p2 = _task_id(seed)
        seed += 1
        if _dep_index.dependency_shard_hex(cand_p2) == shard_hex and cand_p2.value > p1.value:
            p2 = cand_p2
            break
    _put_task(task_store, ptx, p1)
    _put_task(task_store, ptx, p2)
    cow, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)

    p1_deps = sorted(_task_id(5000 + i).value for i in range(3200))
    p2_deps = sorted(_task_id(15_000 + i).value for i in range(1600))
    page0 = _pack_rows_to_target_bytes([{"p": p1.value, "d": d} for d in p1_deps[:1600]], target_bytes=54_000)
    page1 = _pack_rows_to_target_bytes([{"p": p1.value, "d": d} for d in p1_deps[1600:]], target_bytes=54_000)
    page2 = _pack_rows_to_target_bytes([{"p": p2.value, "d": d} for d in p2_deps], target_bytes=54_000)
    assert len(page0) > 1000 and len(page1) > 1000 and len(page2) > 1000

    expected_map = {
        p1.value: sorted({r["d"] for r in page0 + page1}),
        p2.value: sorted({r["d"] for r in page2}),
    }
    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 0, [page0, page1, page2])

    cur: DependencyRebuildCursor | None = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="emit_pages",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
        merge_head=0,
        merge_tail=1,
    )

    # Run under sub_budget=139_264 (P1 spans two ~54 KiB pages, P2 sits on page 2) and verify lossless equality.
    for _ in range(80):
        res = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(), cursor=cur)
        assert res.status == "in_progress", f"Unexpected status {res.status} ({res.exhausted_reason})"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "finalize":
            break
    else:
        pytest.fail("DependencyIndex overflow emit_pages did not reach finalize within 80 steps")

    assert cur is not None
    assert cur.entry_count == 2
    emitted = _collect_emitted_map(cow, cur.candidate)
    assert emitted == expected_map

    # Also verify ovf_partial == True splitting when remaining bytes after env+next_env are < full ovf chunk (~15 KiB).
    cow2, live_graph2, ev2, cand2 = _init_candidate(idx, store, fences, shard_hex)
    _write_spill_run(cow2, cand2.candidate_gen, cand2.incarnation, cand2.target_rev, 0, [page0, page1, page2])
    cur2: DependencyRebuildCursor | None = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="emit_pages",
        graph_rev=live_graph2.graph_rev,
        graph_incarnation=live_graph2.cell_incarnation,
        scope_evidence=ev2,
        candidate=cand2,
        merge_head=0,
        merge_tail=1,
    )
    saw_partial_ovf = False
    for _ in range(120):
        res2 = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(nbytes=125_000), cursor=cur2)
        assert res2.status == "in_progress", f"Unexpected status {res2.status} ({res2.exhausted_reason})"
        assert res2.cursor is not None
        if res2.cursor.ovf_prereq_id == p1.value and res2.cursor.emit_page_idx == 0 and res2.cursor.emit_item_idx > 0:
            saw_partial_ovf = True
        cur2 = res2.cursor
        if cur2.phase == "finalize":
            break
    else:
        pytest.fail("DependencyIndex tight-budget overflow emit_pages did not reach finalize within 120 steps")

    assert cur2 is not None
    assert saw_partial_ovf, "Expected overflow chunk splitting (ovf_partial == True) on page 0 under tight budget"
    assert cur2.entry_count == 2
    assert _collect_emitted_map(cow2, cur2.candidate) == expected_map
