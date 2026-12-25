"""Regression tests for Round-5 Track-1 C3 (T1-F8, T1-F7)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.app.commands import admin_ops
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.project.dependency_graph import DependencyCycleError, _shard_name
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest
from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import PlacementMode, SubmissionItemInput, SubmissionRequest, TaskPlacement

_RT_A = "a" * 64
_GEN_A = "0123456789abcdef0123456789abcdef"
_HOST_A = "host-a"
_MACH = kernel.MachineName("gpu-a")
_TS = "2026-06-01T12:00:00Z"


def _setup_store(tmp_path: Path) -> tuple[ProjectStore, kernel.VerifiedActor, kernel.VerifiedActor]:
    shared = tmp_path / "shared"
    dstore = storage.DurableStore()
    proj = ProjectStore(
        shared,
        storage=dstore,
        now_fn=lambda: datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
        require_class_a_for_multiwriter=False,
    )
    rt = kernel.RuntimeId(_RT_A)
    gen = kernel.Incarnation(_GEN_A)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACH)
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACH,
        runtime_id=rt,
        executor_epoch=kernel.Epoch(1),
        registration_generation=gen,
    )
    proj.initialize_project(actor=cli_actor, project_id=kernel.ProjectId("proj-r5-c3"))
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=_MACH,
            runtime_id=rt,
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId(_HOST_A),
            registration_generation=gen,
            lease_ttl_seconds=3600.0,
        ),
        actor=cli_actor,
    )
    return proj, cli_actor, agent_actor


def _make_item(
    *,
    command: tuple[str, ...] = ("true",),
    depends_on: tuple[kernel.TaskId, ...] = (),
    task_id: kernel.TaskId | None = None,
) -> SubmissionItemInput:
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACH,))
    return SubmissionItemInput(
        command=command,
        working_directory="/tmp",
        lane=kernel.Lane.CPU,
        requested_gpus=0,
        requested_cpus=1,
        placement=placement,
        depends_on_task_ids=depends_on,
        task_id=task_id,
    )


def _submit_batch(
    proj: ProjectStore,
    actor: kernel.VerifiedActor,
    items: tuple[SubmissionItemInput, ...],
    *,
    idem_key: str,
) -> tuple[kernel.TaskId, ...]:
    prepared = proj.prepare_submission(
        SubmissionRequest(items=items, idempotency_key=idem_key),
        actor=actor,
        updated_at=_TS,
    )
    res = proj.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=actor,
        updated_at=_TS,
    )
    assert res.status == "committed"
    return res.task_ids


def _pick_task_id(
    prefix: str, *, excluded_shards: set[str] = frozenset(), required_shard: str | None = None
) -> kernel.TaskId:
    for i in range(1000):
        cand = kernel.TaskId(f"{prefix}{i:0{12 - len(prefix)}d}")
        sh = _shard_name(cand)
        if sh in excluded_shards:
            continue
        if required_shard is not None and sh != required_shard:
            continue
        return cand
    raise AssertionError(f"Could not find task id for prefix={prefix!r}")


def _complete_task(
    proj: ProjectStore,
    agent_actor: kernel.VerifiedActor,
    task_id: kernel.TaskId,
    *,
    idx: int,
) -> None:
    task_before = proj.reader.read_task(task_id, ensure_durable=True)
    assert task_before is not None
    proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId(f"tx-claim-{idx:04d}"),
            machine_name=_MACH,
            acquisition_id=kernel.AcquisitionId(f"acq-{idx:04d}"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            expected_task_rev=kernel.ExpectedRevision(task_before.rev),
            updated_at=_TS,
        ),
        actor=agent_actor,
    )
    task = proj.reader.read_task(task_id, ensure_durable=True)
    assert task is not None
    assert task.current_attempt is not None
    assert task.active_claim is not None
    proj.commit_terminal(
        CommitTerminalRequest(
            task_id=task_id,
            attempt_id=task.current_attempt.attempt_id,
            fencing_token=task.active_claim.fencing_token,
            terminal_phase="succeeded",
            tx_id=kernel.TxId(f"tx-term-{idx:04d}"),
            expected_rev=kernel.ExpectedRevision(task.rev),
            completed_at=_TS,
            exit_code=0,
        ),
        actor=agent_actor,
    )
    done = proj.reader.read_task(task_id, ensure_durable=True)
    assert done is not None and done.phase == "succeeded"


# ---------------------------------------------------------------------------
# T1-F8: Lazy per-shard edge loading & reachable-closure cycle detection
# ---------------------------------------------------------------------------


def test_t1_f8_unrelated_corrupt_shard_does_not_block_preview_or_submission(tmp_path: Path) -> None:
    proj, cli_actor, _agent = _setup_store(tmp_path)
    dep_store = proj._services().dependency_graph

    u1 = _pick_task_id("e1")
    bad_shard = _shard_name(u1)
    u2 = _pick_task_id("e2", required_shard=bad_shard)
    a = _pick_task_id("aa", excluded_shards={bad_shard})
    b = _pick_task_id("bb", excluded_shards={bad_shard})
    c = _pick_task_id("cc", excluded_shards={bad_shard})

    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "u1"), task_id=u1),
            _make_item(command=("echo", "u2"), depends_on=(u1,), task_id=u2),
        ),
        idem_key="sub-bad-shard",
    )
    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "a"), task_id=a),
            _make_item(command=("echo", "b"), depends_on=(a,), task_id=b),
        ),
        idem_key="sub-good-chain",
    )

    snap = dep_store.read_dependency_graph(ensure_durable=True)
    assert bad_shard in snap.edge_shards
    bad_ref = snap.edge_shards[bad_shard]
    bad_page_path = proj.layout.dependency_graph_dir / bad_ref.ref
    bad_page_path.write_text("{corrupt-json", encoding="utf-8")

    # Preview on an unrelated shard must succeed without touching bad_shard.
    req = SubmissionRequest(
        items=(_make_item(command=("echo", "c"), depends_on=(b,), task_id=c),),
        idempotency_key="sub-c-after-corrupt",
    )
    preview = proj.preview_submission(req, actor=cli_actor)
    assert preview.has_dependency_cycle is False

    # Actual submission + publication cycle check must also succeed without touching bad_shard.
    committed = _submit_batch(proj, cli_actor, req.items, idem_key=req.idempotency_key or "sub-c-after-corrupt")
    assert committed == (c,)


def test_t1_f8_multihop_cycle_and_corrupt_reachable_shard_still_rejected(tmp_path: Path) -> None:
    proj, cli_actor, _agent = _setup_store(tmp_path)
    dep_store = proj._services().dependency_graph

    a = _pick_task_id("ma")
    b = _pick_task_id("mb")
    c = _pick_task_id("mc")
    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "a"), task_id=a),
            _make_item(command=("echo", "b"), depends_on=(a,), task_id=b),
        ),
        idem_key="sub-ab",
    )

    # Preview detects multi-hop cycle: batch adds c -> b, and persisted b -> a; add d -> c, a?
    # Note: register_submission_edges tests batch overlay against persisted b -> a directly.
    x = _pick_task_id("mx")
    y = _pick_task_id("my")
    batch_internal_cycle = SubmissionRequest(
        items=(
            _make_item(command=("echo", "x"), depends_on=(y,), task_id=x),
            _make_item(command=("echo", "y"), depends_on=(x,), task_id=y),
        ),
        idempotency_key="sub-xy-cycle",
    )
    assert proj.preview_submission(batch_internal_cycle, actor=cli_actor).has_dependency_cycle is True

    # Multi-hop cycle through persisted b -> a: {a: (c,), c: (b,)}.
    with pytest.raises(DependencyCycleError):
        dep_store.register_submission_edges(
            {a: (c,), c: (b,)},
            tx_id=kernel.TxId("tx-multihop-cycle"),
            actor=cli_actor,
            updated_at=_TS,
        )

    # Corrupting a shard that IS reachable from the new batch must fail closed.
    snap = dep_store.read_dependency_graph(ensure_durable=True)
    b_shard = _shard_name(b)
    b_ref = snap.edge_shards[b_shard]
    (proj.layout.dependency_graph_dir / b_ref.ref).write_text("{corrupt", encoding="utf-8")

    with pytest.raises(kernel.FailClosedError):
        proj.preview_submission(
            SubmissionRequest(
                items=(_make_item(command=("echo", "c"), depends_on=(b,), task_id=c),),
                idempotency_key="sub-c-reachable-corrupt",
            ),
            actor=cli_actor,
        )


def test_t1_f8_register_submission_edges_reads_only_reachable_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj, cli_actor, _agent = _setup_store(tmp_path)
    dep_store = proj._services().dependency_graph

    u1 = _pick_task_id("r1")
    u_shard = _shard_name(u1)
    u2 = _pick_task_id("r2", required_shard=u_shard)
    a0 = _pick_task_id("r0", excluded_shards={u_shard})
    a = _pick_task_id("ra", excluded_shards={u_shard})
    b = _pick_task_id("rb", excluded_shards={u_shard})

    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "u1"), task_id=u1),
            _make_item(command=("echo", "u2"), depends_on=(u1,), task_id=u2),
            _make_item(command=("echo", "a0"), task_id=a0),
            _make_item(command=("echo", "a"), depends_on=(a0,), task_id=a),
        ),
        idem_key="sub-seed",
    )

    snap = dep_store.read_dependency_graph(ensure_durable=True)
    u_ref = snap.edge_shards[u_shard].ref
    a_ref = snap.edge_shards[_shard_name(a)].ref
    read_refs: list[str] = []
    orig_read = dep_store._read_shard_entries

    def _spy(shard_ref, *, ensure_durable: bool = False):
        read_refs.append(shard_ref.ref)
        return orig_read(shard_ref, ensure_durable=ensure_durable)

    monkeypatch.setattr(dep_store, "_read_shard_entries", _spy)
    dep_store.register_submission_edges(
        {b: (a,)},
        tx_id=kernel.TxId("tx-spy-check"),
        actor=cli_actor,
        updated_at=_TS,
    )
    assert a_ref in read_refs
    assert u_ref not in read_refs
    assert len(read_refs) == len(set(read_refs))


# ---------------------------------------------------------------------------
# T1-F7: clean_project verifies DependencyIndex coverage before cleanup_pending
# ---------------------------------------------------------------------------


def test_t1_f7_clean_project_fails_closed_when_dependency_index_unverified(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    p, t = _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "p"), task_id=kernel.TaskId("p10000000000")),
            _make_item(
                command=("echo", "t"),
                depends_on=(kernel.TaskId("p10000000000"),),
                task_id=kernel.TaskId("t10000000000"),
            ),
        ),
        idem_key="sub-dep-clean",
    )
    _complete_task(proj, agent_actor, p, idx=1)
    _complete_task(proj, agent_actor, t, idx=2)

    # Dependency graph rev > 0, and DependencyIndex has not been built/repaired yet.
    with pytest.raises(OperationalError) as exc_info:
        admin_ops.clean_project(
            proj.layout.shared_root,
            task_ids=(t,),
            machine_name=_MACH,
            prepare_only=True,
            require_class_a_for_multiwriter=False,
        )
    assert exc_info.value.code == "dependency_index_unverified"
    assert "qexp admin repair" in str(exc_info.value)

    # cleanup_pending must NOT have been mutated on either task.
    t_after = proj.reader.read_task(t, ensure_durable=True)
    p_after = proj.reader.read_task(p, ensure_durable=True)
    assert t_after is not None and t_after.control.cleanup_pending is False
    assert t_after.control.cleanup_op_id is None
    assert p_after is not None and p_after.control.cleanup_pending is False
    assert p_after.control.cleanup_op_id is None


def test_t1_f7_clean_project_blocks_live_dependents_and_allows_clean_leaf_after_repair(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    p, t = _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "p"), task_id=kernel.TaskId("p20000000000")),
            _make_item(
                command=("echo", "t"),
                depends_on=(kernel.TaskId("p20000000000"),),
                task_id=kernel.TaskId("t20000000000"),
            ),
        ),
        idem_key="sub-dep-clean-2",
    )
    _complete_task(proj, agent_actor, p, idx=10)
    _complete_task(proj, agent_actor, t, idx=11)

    from qqtools.plugins.qexp.project.scope_fence import CommitScopeRebuildRequest, ScopeFenceStore
    from qqtools.plugins.qexp.projections.dependencies.index import DependencyIndex, dependency_shard_hex

    durable = storage.DurableStore()
    pid = proj.reader.read_project_identity().project_id
    dep_graph_snap = proj.reader.read_dependency_graph(ensure_durable=True)
    dep_graph_scope = kernel.ScopeKey("dep:graph")
    existing_dg = proj.reader.read_scope_fence(dep_graph_scope, ensure_durable=True)
    assert existing_dg is not None
    fences = ScopeFenceStore(proj.layout, project_id=pid, storage=durable, locks=proj.locks)
    with (
        proj.locks.shared(proj.locks.schema_key(), create=False),
        proj.locks.exclusive(proj.locks.scope_key(dep_graph_scope)),
    ):
        fences.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=dep_graph_scope,
                expected_rev=kernel.ExpectedRevision(existing_dg.rev),
                tx_id=kernel.TxId("tx-clean-dep-graph"),
                covered_rev=existing_dg.rev.value + 1,
                domain_meta={"covered_graph_rev": dep_graph_snap.graph_rev},
                clear_tx_ids=tuple(intent.tx_id for intent in existing_dg.pending.values()),
                updated_at=_TS,
            ),
            actor=cli_actor,
        )
    dep_idx = DependencyIndex(
        proj.layout,
        project_id=pid,
        storage=durable,
        locks=proj.locks,
        reader=proj.reader,
        project_store=proj,
    )
    for hx in {dependency_shard_hex(p), dependency_shard_hex(t)}:
        dep_idx.rebuild_shard(hx, actor=cli_actor)

    # Prerequisite p still has live dependent t -> rejected without mutating cleanup_pending.
    with pytest.raises(OperationalError) as exc_dep:
        admin_ops.clean_project(
            proj.layout.shared_root,
            task_ids=(p,),
            machine_name=_MACH,
            prepare_only=True,
            require_class_a_for_multiwriter=False,
        )
    assert exc_dep.value.code == "task_has_live_dependents"
    p_after = proj.reader.read_task(p, ensure_durable=True)
    assert p_after is not None and p_after.control.cleanup_pending is False

    # Leaf t has zero dependents and verified DependencyIndex coverage -> prepare succeeds.
    res = admin_ops.clean_project(
        proj.layout.shared_root,
        task_ids=(t,),
        machine_name=_MACH,
        prepare_only=True,
        require_class_a_for_multiwriter=False,
    )
    assert len(res["prepared_obligations"]) == 1


def test_t1_f8_transitive_prereq_missing_or_cleaned_rejected(tmp_path: Path) -> None:
    proj, cli_actor, _agent = _setup_store(tmp_path)
    a = _pick_task_id("ta")
    b = _pick_task_id("tb")
    c = _pick_task_id("tc")
    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "a"), task_id=a),
            _make_item(command=("echo", "b"), depends_on=(a,), task_id=b),
        ),
        idem_key="sub-trans-ab",
    )

    # Remove transitive prerequisite task record A (B still exists and points to A in dep graph).
    task_a_dir = proj.layout.task_dir(a)
    for child in task_a_dir.iterdir():
        if child.is_file():
            child.unlink()

    with pytest.raises(kernel.ValidationError) as exc_info:
        proj.preview_submission(
            SubmissionRequest(
                items=(_make_item(command=("echo", "c"), depends_on=(b,), task_id=c),),
                idempotency_key="sub-trans-c",
            ),
            actor=cli_actor,
        )
    assert exc_info.value.code == "prereq_not_found"
    assert a.value in str(exc_info.value)


def test_t1_f8_register_submission_edges_cas_lost_retry_stays_reachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj, cli_actor, _agent = _setup_store(tmp_path)
    dep_store = proj._services().dependency_graph

    u1 = _pick_task_id("c1")
    bad_shard = _shard_name(u1)
    u2 = _pick_task_id("c2", required_shard=bad_shard)
    a = _pick_task_id("ca", excluded_shards={bad_shard})
    b = _pick_task_id("cb", excluded_shards={bad_shard})

    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "u1"), task_id=u1),
            _make_item(command=("echo", "u2"), depends_on=(u1,), task_id=u2),
            _make_item(command=("echo", "a"), task_id=a),
        ),
        idem_key="sub-cas-seed",
    )

    # Corrupt unrelated historical shard.
    snap = dep_store.read_dependency_graph(ensure_durable=True)
    (proj.layout.dependency_graph_dir / snap.edge_shards[bad_shard].ref).write_text("{corrupt", encoding="utf-8")

    orig_publish = dep_store._publish_graph_cas
    calls = {"n": 0}

    def _lost_once(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return storage.Lost(winner_rev=snap.graph_rev, winner_tx_id="tx-competing")
        return orig_publish(*args, **kwargs)

    monkeypatch.setattr(dep_store, "_publish_graph_cas", _lost_once)
    dep_store.register_submission_edges(
        {b: (a,)},
        tx_id=kernel.TxId("tx-cas-retry"),
        actor=cli_actor,
        updated_at=_TS,
    )
    assert calls["n"] == 2


def test_t1_f7_missing_dep_graph_fence_on_empty_graph_fails_closed(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    (t,) = _submit_batch(
        proj,
        cli_actor,
        (_make_item(command=("echo", "solo"), task_id=kernel.TaskId("s10000000000")),),
        idem_key="sub-solo-empty",
    )
    _complete_task(proj, agent_actor, t, idx=20)

    # Remove dep:graph fence file on an otherwise empty graph -> must NOT fail open!
    dep_graph_dir = proj.layout.scope_dir(kernel.ScopeKey("dep:graph"))
    for path in dep_graph_dir.rglob("*"):
        if path.is_file():
            path.unlink()

    with pytest.raises(OperationalError) as exc_info:
        admin_ops.clean_project(
            proj.layout.shared_root,
            task_ids=(t,),
            machine_name=_MACH,
            prepare_only=True,
            require_class_a_for_multiwriter=False,
        )
    assert exc_info.value.code == "dependency_index_unverified"
    after = proj.reader.read_task(t, ensure_durable=True)
    assert after is not None and after.control.cleanup_pending is False


def test_t1_f7_verify_reverse_coverage_runs_atomically_under_dep_and_task_locks(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.cleanup import CleanupPrepareRequest

    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    (t,) = _submit_batch(
        proj,
        cli_actor,
        (_make_item(command=("echo", "atomic"), task_id=kernel.TaskId("s20000000000")),),
        idem_key="sub-atomic-clean",
    )
    _complete_task(proj, agent_actor, t, idx=21)

    called: list[kernel.TaskId] = []

    def _verifier(tid: kernel.TaskId) -> None:
        proj.locks.assert_held(proj.locks.dependency_graph_key(), min_mode="exclusive")
        proj.locks.assert_held(proj.locks.task_key(tid), min_mode="exclusive")
        called.append(tid)
        raise OperationalError("boom unverified", code="dependency_index_unverified")

    with pytest.raises(OperationalError) as exc_info:
        proj.prepare_task_cleanup(
            CleanupPrepareRequest(task_id=t),
            actor=cli_actor,
            verify_reverse_coverage=_verifier,
        )
    assert exc_info.value.code == "dependency_index_unverified"
    assert called == [t]
    after = proj.reader.read_task(t, ensure_durable=True)
    assert after is not None and after.control.cleanup_pending is False


def test_t1_f8_continue_submission_overlays_dep_free_candidate_on_corrupt_shard(tmp_path: Path) -> None:
    proj, cli_actor, _agent = _setup_store(tmp_path)
    dep_store = proj._services().dependency_graph

    u1 = _pick_task_id("f1")
    bad_shard = _shard_name(u1)
    u2 = _pick_task_id("f2", required_shard=bad_shard)
    t_leaf = _pick_task_id("f3", required_shard=bad_shard)
    t_child = _pick_task_id("fc", excluded_shards={bad_shard})

    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "u1"), task_id=u1),
            _make_item(command=("echo", "u2"), depends_on=(u1,), task_id=u2),
        ),
        idem_key="sub-bad-overlay",
    )
    snap = dep_store.read_dependency_graph(ensure_durable=True)
    (proj.layout.dependency_graph_dir / snap.edge_shards[bad_shard].ref).write_text("{corrupt", encoding="utf-8")

    # t_leaf is dependency-free on bad_shard; t_child depends on t_leaf in the same grouped submission.
    committed = _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "leaf"), task_id=t_leaf),
            _make_item(command=("echo", "child"), depends_on=(t_leaf,), task_id=t_child),
        ),
        idem_key="sub-overlay-group",
    )
    assert set(committed) == {t_leaf, t_child}


def test_t1_f8_continue_submission_rejects_missing_transitive_prereq(tmp_path: Path) -> None:
    proj, cli_actor, _agent = _setup_store(tmp_path)
    a = _pick_task_id("xa")
    b = _pick_task_id("xb")
    c = _pick_task_id("xc")
    _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "a"), task_id=a),
            _make_item(command=("echo", "b"), depends_on=(a,), task_id=b),
        ),
        idem_key="sub-cont-trans-ab",
    )
    prepared = proj.prepare_submission(
        SubmissionRequest(
            items=(_make_item(command=("echo", "c"), depends_on=(b,), task_id=c),),
            idempotency_key="sub-cont-trans-c",
        ),
        actor=cli_actor,
        updated_at=_TS,
    )
    for child in proj.layout.task_dir(a).iterdir():
        if child.is_file():
            child.unlink()
    with pytest.raises(kernel.ValidationError) as exc_info:
        proj.continue_submission(
            prepared.operation_id,
            kernel.ExpectedRevision(prepared.prepared_rev),
            actor=cli_actor,
            updated_at=_TS,
        )
    assert exc_info.value.code == "prereq_not_found"


def test_t1_f7_empty_graph_clean_vs_dirty_dep_graph_on_prepare_only_false(tmp_path: Path) -> None:
    from qqtools.plugins.qexp import project
    from qqtools.plugins.qexp.projections.dependencies.index import DependencyIndex, dependency_shard_hex

    dep_graph_scope = kernel.ScopeKey("dep:graph")
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    (t_clean, t_dirty) = _submit_batch(
        proj,
        cli_actor,
        (
            _make_item(command=("echo", "solo-clean"), task_id=kernel.TaskId("s30000000000")),
            _make_item(command=("echo", "solo-dirty"), task_id=kernel.TaskId("s31000000000")),
        ),
        idem_key="sub-empty-clean-vs-dirty",
    )
    _complete_task(proj, agent_actor, t_clean, idx=30)
    _complete_task(proj, agent_actor, t_dirty, idx=31)

    # 1. Verified clean empty dep:graph (graph_rev == 0, covered_graph_rev == 0) proves 0 dependents
    #    for both cleanup preparation and finalization without stalling in WAITING.
    res_clean = admin_ops.clean_project(
        proj.layout.shared_root,
        task_ids=(t_clean,),
        machine_name=_MACH,
        prepare_only=True,
        require_class_a_for_multiwriter=False,
    )
    assert len(res_clean["prepared_obligations"]) == 1

    # 2. If dep:graph is stale/dirty (covered_graph_rev != 0 or pending writes) without a shard fence,
    #    clean_project(prepare_only=False) must fail closed without mutating cleanup_pending=True.
    cur_fence = proj.reader.read_scope_fence(dep_graph_scope, ensure_durable=True)
    assert cur_fence is not None
    with (
        proj.locks.shared(proj.locks.schema_key(), create=False),
        proj.locks.exclusive(proj.locks.scope_key(dep_graph_scope)),
    ):
        proj.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=dep_graph_scope,
                expected_rev=kernel.ExpectedRevision(cur_fence.rev),
                tx_id=kernel.TxId("stale-dep-graph-meta"),
                covered_rev=cur_fence.rev.value + 1,
                domain_meta={"covered_graph_rev": 99},
                updated_at=_TS,
            ),
            actor=cli_actor,
        )
    with pytest.raises(OperationalError) as exc_info:
        admin_ops.clean_project(
            proj.layout.shared_root,
            task_ids=(t_dirty,),
            machine_name=_MACH,
            prepare_only=False,
            require_class_a_for_multiwriter=False,
        )
    assert exc_info.value.code == "dependency_index_unverified"
    after = proj.reader.read_task(t_dirty, ensure_durable=True)
    assert after is not None and after.control.cleanup_pending is False

    # 3. After repairing dep:graph and rebuilding the shard fence, cleanup preparation succeeds.
    cur_fence2 = proj.reader.read_scope_fence(dep_graph_scope, ensure_durable=True)
    assert cur_fence2 is not None
    with (
        proj.locks.shared(proj.locks.schema_key(), create=False),
        proj.locks.exclusive(proj.locks.scope_key(dep_graph_scope)),
    ):
        proj.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=dep_graph_scope,
                expected_rev=kernel.ExpectedRevision(cur_fence2.rev),
                tx_id=kernel.TxId("repair-dep-graph-meta"),
                covered_rev=cur_fence2.rev.value + 1,
                domain_meta={"covered_graph_rev": 0},
                updated_at=_TS,
            ),
            actor=cli_actor,
        )
    dep_idx = DependencyIndex(
        proj.layout,
        project_id=proj.reader.read_project_identity().project_id,
        storage=storage.DurableStore(),
        locks=proj.locks,
        reader=proj.reader,
        project_store=proj,
    )
    dep_idx.rebuild_shard(dependency_shard_hex(t_dirty), actor=cli_actor)
    res = admin_ops.clean_project(
        proj.layout.shared_root,
        task_ids=(t_dirty,),
        machine_name=_MACH,
        prepare_only=True,
        require_class_a_for_multiwriter=False,
    )
    assert len(res["prepared_obligations"]) == 1
