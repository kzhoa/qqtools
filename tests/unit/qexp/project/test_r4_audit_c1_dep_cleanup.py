"""Regression tests for Wave-4 Audit Track R4-C1 (P0-1, P0-2, P1-1, P1-2, P1-3, T3-P1-3)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project.cleanup import (
    CleanupAckRequest,
    CleanupPrepareRequest,
    FinalizeTaskCleanupStepRequest,
)
from qqtools.plugins.qexp.project.dependency_graph import DependencyEditRequest, DependencyGraphStore, _tx_hash
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import (
    PlacementMode,
    SubmissionItemInput,
    SubmissionRequest,
    TaskPlacement,
    _hash_tx_id,
    _normalize_request,
)

_RT_A = "a" * 64
_GEN_A = "0123456789abcdef0123456789abcdef"
_HOST_A = "host-a"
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
    mach = kernel.MachineName("gpu-a")
    rt = kernel.RuntimeId(_RT_A)
    gen = kernel.Incarnation(_GEN_A)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=mach)
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=mach,
        runtime_id=rt,
        executor_epoch=kernel.Epoch(1),
        registration_generation=gen,
    )
    proj.initialize_project(actor=cli_actor, project_id=kernel.ProjectId("proj-r4-c1"))
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=mach,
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
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(kernel.MachineName("gpu-a"),))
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


def _submit(
    proj: ProjectStore,
    actor: kernel.VerifiedActor,
    item: SubmissionItemInput,
    *,
    idem_key: str,
) -> kernel.TaskId:
    prepared = proj.prepare_submission(
        SubmissionRequest(items=(item,), idempotency_key=idem_key),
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
    return res.task_ids[0]


def test_p0_1_stale_continuation_cannot_overwrite_committed_dependency_edit(tmp_path: Path) -> None:
    """T1-P0-1: A stale continuation seeing a COMMITTED manifest must replay without overwriting D->Q."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    q_id = _submit(proj, cli_actor, _make_item(command=("echo", "Q")), idem_key="sub-q")

    # Prepare D -> P.
    prepared = proj.prepare_submission(
        SubmissionRequest(items=(_make_item(command=("echo", "D"), depends_on=(p_id,)),), idempotency_key="sub-d"),
        actor=cli_actor,
        updated_at=_TS,
    )

    # First continuation simulates pausing before dependency registration: commit via second continuation first.
    second = proj.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli_actor,
        updated_at=_TS,
    )
    d_id = second.task_ids[0]
    assert svcs.dependency_graph.read_all_edges(ensure_durable=True)[d_id.value] == (p_id,)

    # Edit D's dependency from P -> Q.
    edit = svcs.dependency_graph.edit_dependencies(
        DependencyEditRequest(task_id=d_id, depends_on_task_ids=(q_id,)),
        actor=cli_actor,
        updated_at=_TS,
    )
    assert edit.depends_on_task_ids == (q_id,)
    assert svcs.dependency_graph.read_all_edges(ensure_durable=True)[d_id.value] == (q_id,)

    # Now resume the stale continuation directly at dependency registration using the locked validator.
    with pytest.raises(kernel.ConflictError) as exc_info:
        svcs.submission_service._validate_manifest_and_group_locked(
            prepared.operation_id,
            None,
            ensure_group_pending=False,
            require_prepared=True,
        )
    assert exc_info.value.code == "submission_already_committed"

    # Full continuation also replays cleanly and leaves authoritative graph at D -> Q.
    stale_res = proj.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli_actor,
        updated_at=_TS,
    )
    assert stale_res.status == "committed"
    assert stale_res.replayed is True
    assert svcs.dependency_graph.read_all_edges(ensure_durable=True)[d_id.value] == (q_id,)
    task_d = svcs.submission_service._tasks.read_task(d_id, ensure_durable=True)
    assert task_d is not None
    assert svcs.submission_service._tasks.resolve_depends_on_task_ids(task_d) == (q_id,)


def test_p0_2_rejects_cleanup_pending_and_draft_prereqs(tmp_path: Path) -> None:
    """T1-P0-2: edit_dependencies rejects prerequisites pending cleanup or from uncommitted drafts."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")

    # Mark P terminal and prepare cleanup (sets cleanup_pending=True).
    p_task = svcs.submission_service._tasks.read_task(p_id, ensure_durable=True)
    assert p_task is not None and p_task.rev is not None and p_task.cell_incarnation is not None
    from dataclasses import replace

    terminal_p = replace(p_task, phase="succeeded", phase_changed_at=_TS, updated_at=_TS)
    with proj.locks.shared(proj.locks.schema_key()), proj.locks.exclusive(proj.locks.task_key(p_id)):
        outcome = svcs.submission_service._tasks.cell(p_id).cas_publish(
            p_task.rev.value,
            terminal_p.to_payload(),
            tx_id="tx-term-p",
            commit_nonce="0" * 32,
            causal_chain_verifier=svcs.submission_service._tasks.build_causal_chain_verifier(p_id),
            expected_incarnation=p_task.cell_incarnation.value,
        )
    assert isinstance(outcome, storage.Won)

    prep_clean = svcs.cleanup_service.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=p_id, due_at=_TS),
        actor=cli_actor,
    )
    assert prep_clean.obligation_id is not None

    with pytest.raises(kernel.ConflictError) as exc_info:
        svcs.dependency_graph.edit_dependencies(
            DependencyEditRequest(task_id=d_id, depends_on_task_ids=(p_id,)),
            actor=cli_actor,
            updated_at=_TS,
        )
    assert exc_info.value.code == "task_cleanup_pending"

    # Draft prerequisite from a PREPARED (uncommitted) submission must also be rejected.
    draft_sub = proj.prepare_submission(
        SubmissionRequest(items=(_make_item(command=("echo", "draft")),), idempotency_key="sub-draft"),
        actor=cli_actor,
        updated_at=_TS,
    )
    items = list(svcs.submission_service._pages.iter_plan_items(draft_sub.operation_id, ensure_durable=True))
    manifest = svcs.submission_service._pages.read_manifest(draft_sub.operation_id, ensure_durable=True)
    assert manifest is not None
    draft_tid = items[0].task_id
    svcs.submission_service._create_draft_task(
        manifest,
        items[0],
        queue_rank=100,
        group_seq=None,
        resolved_group_live_progress=None,
        actor=cli_actor,
        updated_at=_TS,
        mutation_fence=None,
    )
    with pytest.raises(kernel.ConflictError) as draft_exc:
        svcs.dependency_graph.edit_dependencies(
            DependencyEditRequest(task_id=d_id, depends_on_task_ids=(draft_tid,)),
            actor=cli_actor,
            updated_at=_TS,
        )
    assert draft_exc.value.code == "prereq_not_committed"


def test_p0_2_cleanup_finalization_fails_closed_if_dependent_appeared(tmp_path: Path) -> None:
    """T1-P0-2: _ensure_tombstone_first checks dependents under DEP(30,EX)->TASK(50,EX) and refuses tombstone."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")

    from dataclasses import replace

    p_task = svcs.submission_service._tasks.read_task(p_id, ensure_durable=True)
    assert p_task is not None and p_task.rev is not None and p_task.cell_incarnation is not None
    terminal_p = replace(p_task, phase="succeeded", phase_changed_at=_TS, updated_at=_TS)
    with proj.locks.shared(proj.locks.schema_key()), proj.locks.exclusive(proj.locks.task_key(p_id)):
        assert isinstance(
            svcs.submission_service._tasks.cell(p_id).cas_publish(
                p_task.rev.value,
                terminal_p.to_payload(),
                tx_id="tx-term-p2",
                commit_nonce="1" * 32,
                causal_chain_verifier=svcs.submission_service._tasks.build_causal_chain_verifier(p_id),
                expected_incarnation=p_task.cell_incarnation.value,
            ),
            storage.Won,
        )

    prep_clean = svcs.cleanup_service.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=p_id, due_at=_TS),
        actor=cli_actor,
    )
    for req_machine in prep_clean.required_machines:
        ack_res = svcs.cleanup_service.record_cleanup_ack(
            CleanupAckRequest(
                obligation_id=prep_clean.obligation_id,
                task_id=p_id,
                machine_name=req_machine,
                proof_kind="verified_no_local_residue",
                receipt_id=f"rcpt-{req_machine.value}",
                receipt_digest=kernel.Digest("a" * 64),
                verified_attempt_ids=frozenset(),
                acknowledged_at=_TS,
            ),
            actor=cli_actor,
        )
        assert ack_res.status in {"recorded", "already_recorded"}
    # Simulate a dependent edge D -> P having committed before finalization.
    svcs.dependency_graph.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=kernel.TxId("tx-late-dep"),
        actor=cli_actor,
        updated_at=_TS,
    )

    with pytest.raises(kernel.ConflictError) as exc_info:
        svcs.cleanup_service.finalize_task_cleanup_step(
            FinalizeTaskCleanupStepRequest(
                obligation_id=prep_clean.obligation_id,
                task_id=p_id,
                cleaned_at=_TS,
            ),
            budget=kernel.WorkBudget(kernel.WorkBudgetPolicy(items_limit=50, operations_limit=256), clock_ns=lambda: 0),
            actor=cli_actor,
        )
    assert exc_info.value.code == "task_has_dependents"
    assert not svcs.submission_service._tasks.has_tombstone(p_id)


def test_p1_1_unmaterialized_dependency_edit_blocks_commit_claim(tmp_path: Path) -> None:
    """T1-P1-1: Crash after graph CAS before Task materialization must block CommitClaim for Task A."""
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    svcs = proj._services()
    a_id = _submit(proj, cli_actor, _make_item(command=("echo", "A")), idem_key="sub-a")
    b_id = _submit(proj, cli_actor, _make_item(command=("echo", "B")), idem_key="sub-b")

    class _CrashAfterGraphCas(RuntimeError):
        pass

    with pytest.raises(_CrashAfterGraphCas):
        svcs.dependency_graph.edit_dependencies(
            DependencyEditRequest(task_id=a_id, depends_on_task_ids=(b_id,)),
            actor=cli_actor,
            updated_at=_TS,
            _inject_crash_after_graph_cas=lambda _rev: (_ for _ in ()).throw(_CrashAfterGraphCas()),
        )

    # Confirm intermediate state: Task A aggregate still has empty deps, graph has unmaterialized edit.
    task_a = svcs.submission_service._tasks.read_task(a_id, ensure_durable=True)
    assert task_a is not None
    assert svcs.submission_service._tasks.resolve_depends_on_task_ids(task_a) == ()
    assert svcs.dependency_graph.read_all_edges(ensure_durable=True)[a_id.value] == (b_id,)
    assert svcs.dependency_graph.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs

    # CommitClaim must be rejected with dependency_blocked.
    claim_outcome = proj.commit_claim(
        CommitClaimRequest(
            task_id=a_id,
            tx_id=kernel.TxId("tx-claim-a-blocked"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq-a-blocked"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_TS,
        ),
        actor=agent_actor,
    )
    assert claim_outcome.status == "rejected"
    assert claim_outcome.reason is not None
    assert claim_outcome.reason.code == "dependency_blocked"


def test_p1_2_pre_cas_recovery_reconciles_existing_immutable_tx_head(tmp_path: Path) -> None:
    """T1-P1-2: Retry after immutable tx head write (before graph CAS) succeeds without AlreadyExistsError."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")

    tx_id = _hash_tx_id("sub-dep", "op-p12", "0")
    dep_store: DependencyGraphStore = proj._services().dependency_graph
    # Pre-write the exact immutable tx head for graph_rev=1 as if a crash occurred before graph CAS.
    from qqtools.plugins.qexp.project.dependency_graph import _shard_name

    affected_shards = sorted({_shard_name(d_id), _shard_name(p_id)})
    dep_store._write_tx_record(
        graph_rev=1,
        tx_id=tx_id,
        op_kind="submission_edges",
        updates={d_id.value: (p_id,)},
        removed_task_ids=(),
        affected_shards=affected_shards,
        created_at=_TS,
    )
    assert (proj.layout.dependency_tx_dir / f"{1:010d}.{_tx_hash(tx_id)}.json").exists()
    assert dep_store.read_dependency_graph(ensure_durable=True).graph_rev == 0

    snap = dep_store.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=tx_id,
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert snap.graph_rev == 1
    assert dep_store.read_all_edges(ensure_durable=True)[d_id.value] == (p_id,)


def test_p1_3_post_cas_recovery_with_pending_scope_intents(tmp_path: Path) -> None:
    """T1-P1-3: Retry after graph CAS committed while pending scope intents remain must not conflict."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")

    tx_id = _hash_tx_id("sub-dep", "op-p13", "0")
    dep_store = svcs.dependency_graph
    snap1 = dep_store.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=tx_id,
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert snap1.graph_rev == 1

    # Re-create a pending scope intent with expected_graph_rev=1 (simulating crash before projection clear).
    from qqtools.plugins.qexp.project.dependency_graph import _DEP_GRAPH_SCOPE, _graph_scope_touch

    with proj.locks.shared(proj.locks.schema_key()), proj.locks.exclusive(proj.locks.scope_key(_DEP_GRAPH_SCOPE)):
        svcs.scope_fences.mark_pending_pre_write(
            _graph_scope_touch(
                tx_subject_id="dependency-graph",
                min_source_rev=1,
                expected_graph_rev=1,
                op_kind="submission_edges",
                scope_key=_DEP_GRAPH_SCOPE,
            ),
            tx_id=tx_id,
            updated_at=_TS,
            actor=cli_actor,
            bump_on_existing=True,
        )

    # Retrying with the same tx_id must reconcile the committed graph CAS instead of raising scope_tx_intent_conflict.
    snap2 = dep_store.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=tx_id,
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert snap2.graph_rev == snap1.graph_rev
    assert dep_store.read_all_edges(ensure_durable=True)[d_id.value] == (p_id,)


def test_t3_p1_3_raw_worker_delta_and_expected_active_workers_digest() -> None:
    """T3-P1-3 helper: raw_worker_delta/raw_expected_active_workers keep literal 'current' in raw_request_digest."""
    item = SubmissionItemInput(
        command=("echo", "hi"),
        working_directory="/tmp",
        lane=kernel.Lane.CPU,
        requested_gpus=0,
        requested_cpus=1,
    )
    req_a = SubmissionRequest(
        items=(item,),
        target_group=kernel.GroupName("grp"),
        worker_delta={"gpu-a": {"role": "primary"}},
        expected_active_workers=("gpu-a",),
        raw_worker_delta={"current": {"role": "primary"}},
        raw_expected_active_workers=("current",),
    )
    req_b = SubmissionRequest(
        items=(item,),
        target_group=kernel.GroupName("grp"),
        worker_delta={"gpu-b": {"role": "primary"}},
        expected_active_workers=("gpu-b",),
        raw_worker_delta={"current": {"role": "primary"}},
        raw_expected_active_workers=("current",),
    )
    norm_a = _normalize_request(req_a, mode="preview")
    norm_b = _normalize_request(req_b, mode="preview")
    assert norm_a.raw_request_digest == norm_b.raw_request_digest
    assert norm_a.semantic_digest != norm_b.semantic_digest


def test_t3_p1_3_raw_worker_delta_allows_at_all_selector() -> None:
    """T3-P1-3: raw_worker_delta/raw_expected_active_workers accept '@all', while resolved worker_delta rejects it."""
    item = SubmissionItemInput(
        command=("echo", "hi"),
        working_directory="/tmp",
        lane=kernel.Lane.CPU,
        requested_gpus=0,
        requested_cpus=1,
    )
    req_all = SubmissionRequest(
        items=(item,),
        target_group=kernel.GroupName("grp"),
        worker_delta={"gpu-a": {"role": "primary"}, "gpu-b": {"role": "primary"}},
        expected_active_workers=("gpu-a", "gpu-b"),
        raw_worker_delta={"@all": {"role": "primary"}},
        raw_expected_active_workers=("@all",),
    )
    norm_all = _normalize_request(req_all, mode="preview")
    assert norm_all.raw_request_digest.value

    with pytest.raises(kernel.ValidationError):
        SubmissionRequest(
            items=(item,),
            target_group=kernel.GroupName("grp"),
            worker_delta={"@all": {"role": "primary"}},
        )


def test_p0_1_paused_in_flight_continuation_replays_without_overwriting_edit(tmp_path: Path) -> None:
    """T1-P0-1: Real in-flight continuation paused right before register_submission_edges replays cleanly."""
    import threading

    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    q_id = _submit(proj, cli_actor, _make_item(command=("echo", "Q")), idem_key="sub-q")

    prepared = proj.prepare_submission(
        SubmissionRequest(items=(_make_item(command=("echo", "D"), depends_on=(p_id,)),), idempotency_key="sub-d"),
        actor=cli_actor,
        updated_at=_TS,
    )

    entered_dep_reg = threading.Event()
    allow_resume = threading.Event()
    orig_register = svcs.dependency_graph.register_submission_edges
    paused_once = False

    def _pausing_register(*args, **kwargs):
        nonlocal paused_once
        if not paused_once:
            paused_once = True
            entered_dep_reg.set()
            assert allow_resume.wait(timeout=10.0)
        return orig_register(*args, **kwargs)

    stale_result: list[object] = []
    stale_error: list[BaseException] = []
    svcs.dependency_graph.register_submission_edges = _pausing_register  # type: ignore[method-assign]

    def _run_stale() -> None:
        try:
            stale_result.append(
                proj.continue_submission(
                    prepared.operation_id,
                    kernel.ExpectedRevision(prepared.prepared_rev),
                    actor=cli_actor,
                    updated_at=_TS,
                )
            )
        except BaseException as exc:  # pragma: no cover
            stale_error.append(exc)

    thread = threading.Thread(target=_run_stale, daemon=True)
    thread.start()
    assert entered_dep_reg.wait(timeout=10.0)

    # Second continuation commits using the original register_submission_edges (bypassing pause hook).
    second_dep = DependencyGraphStore(
        proj.layout,
        project_id=svcs.project_id,
        storage_store=proj._storage,
        locks=proj.locks,
        task_store=svcs.submission_service._tasks,
        project_tx=svcs.project_tx,
    )
    svcs.dependency_graph.register_submission_edges = orig_register  # type: ignore[method-assign]
    second_res = proj.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli_actor,
        updated_at=_TS,
    )
    d_id = second_res.task_ids[0]
    assert second_dep.read_all_edges(ensure_durable=True)[d_id.value] == (p_id,)
    second_dep.edit_dependencies(
        DependencyEditRequest(task_id=d_id, depends_on_task_ids=(q_id,)),
        actor=cli_actor,
        updated_at=_TS,
    )
    assert second_dep.read_all_edges(ensure_durable=True)[d_id.value] == (q_id,)

    allow_resume.set()
    thread.join(timeout=10.0)
    assert not stale_error, stale_error
    assert len(stale_result) == 1
    assert stale_result[0].replayed is True  # type: ignore[attr-defined]
    assert svcs.dependency_graph.read_all_edges(ensure_durable=True)[d_id.value] == (q_id,)


def test_p1_1_corrupt_and_chained_unmaterialized_tx_refs_fail_closed(tmp_path: Path) -> None:
    """T1-P1-1: Invalid graph_rev, malformed digest, and broken prev_page chains fail closed as blocked."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    a_id = _submit(proj, cli_actor, _make_item(command=("echo", "A")), idem_key="sub-a")
    task_a = svcs.submission_service._tasks.read_task(a_id, ensure_durable=True)
    assert task_a is not None
    claim_svc = svcs.execution_claim_service
    dep_cell = svcs.dependency_graph.cell()

    cases = [
        {"graph_rev": "bad", "tx_id": "t1", "tx_ref": "tx/missing.json", "tx_digest": "a" * 64},
        {"graph_rev": 0, "tx_id": "t1z", "tx_ref": "tx/missing.json", "tx_digest": "a" * 64},
        {"graph_rev": 9, "tx_id": "t2", "tx_ref": None, "tx_digest": "a" * 64},
        {"graph_rev": 9, "tx_id": "t3", "tx_ref": "tx/missing.json", "tx_digest": "not-hex"},
        {"graph_rev": 9, "tx_id": "t4", "tx_ref": "tx/missing.json", "tx_digest": "a" * 64},
    ]
    for idx, bad_ref in enumerate(cases, start=1):
        with proj.locks.shared(proj.locks.schema_key()), proj.locks.exclusive(proj.locks.dependency_graph_key()):
            latest = dep_cell.read_latest(ensure_durable=True)
            exp_rev = 0 if isinstance(latest, storage.CellReadEmpty) else latest.snapshot.rev
            exp_inc = None if isinstance(latest, storage.CellReadEmpty) else latest.snapshot.cell_incarnation
            payload = {
                "schema_format": 7,
                "kind": "dependency_graph",
                "graph_rev": exp_rev + 1,
                "latest_tx_ref": None,
                "unmaterialized_tx_refs": [bad_ref],
                "edge_shards": {},
                "updated_at": _TS,
            }
            target_rev = exp_rev + 1
            assert isinstance(
                dep_cell.cas_publish(
                    exp_rev,
                    payload,
                    tx_id=f"tx-bad-ref-{idx}",
                    commit_nonce=f"{idx:032x}",
                    causal_chain_verifier=lambda head_rev, _tx, n, _t=target_rev: dep_cell.verify_hash_chain_membership(
                        head_rev, _t, n
                    ),
                    expected_incarnation=exp_inc,
                ),
                storage.Won,
            )
        assert claim_svc._has_unmaterialized_dependency_edit(task_a) is True

    # Chained multi-hop tx ref pointing to a missing earlier page must also fail closed.
    head_path = proj.layout.dependency_tx_dir / "0000000099.deadbeefdeadbeef.json"
    proj.layout.dependency_tx_dir.mkdir(parents=True, exist_ok=True)
    receipt = storage.write_immutable_page(
        head_path,
        {
            "schema_format": 7,
            "kind": "dependency_edge_tx",
            "graph_rev": 99,
            "tx_id": "tx-chain-broken",
            "op_kind": "edit_dependencies",
            "items": [],
            "removed_task_ids": [],
            "affected_shards": [],
            "prev_page": {"ref": "tx/0000000099.deadbeefdeadbeef.p000000.00000000.json", "digest": "b" * 64},
            "created_at": _TS,
        },
        budget=storage.PageBudget(max_items=64, max_bytes=65536),
    )
    with proj.locks.shared(proj.locks.schema_key()), proj.locks.exclusive(proj.locks.dependency_graph_key()):
        latest = dep_cell.read_latest(ensure_durable=True)
        assert isinstance(latest, storage.CellReadPresent)
        payload = {
            "schema_format": 7,
            "kind": "dependency_graph",
            "graph_rev": latest.snapshot.rev + 1,
            "latest_tx_ref": None,
            "unmaterialized_tx_refs": [
                {
                    "graph_rev": 99,
                    "tx_id": "tx-chain-broken",
                    "tx_ref": f"tx/{head_path.name}",
                    "tx_digest": receipt.sha256,
                }
            ],
            "edge_shards": {},
            "updated_at": _TS,
        }
        target_rev = latest.snapshot.rev + 1
        assert isinstance(
            dep_cell.cas_publish(
                latest.snapshot.rev,
                payload,
                tx_id="tx-bad-chain",
                commit_nonce="f" * 32,
                causal_chain_verifier=lambda head_rev, _tx, n, _t=target_rev: dep_cell.verify_hash_chain_membership(
                    head_rev, _t, n
                ),
                expected_incarnation=latest.snapshot.cell_incarnation,
            ),
            storage.Won,
        )
    assert claim_svc._has_unmaterialized_dependency_edit(task_a) is True

    # Malformed item entry inside an otherwise valid tx page must also fail closed.
    bad_item_path = proj.layout.dependency_tx_dir / "0000000098.cafebabecafebabe.json"
    bad_item_receipt = storage.write_immutable_page(
        bad_item_path,
        {
            "schema_format": 7,
            "kind": "dependency_edge_tx",
            "graph_rev": 98,
            "tx_id": "tx-bad-item",
            "op_kind": "edit_dependencies",
            "items": [{"task_id": "other-task", "depends_on": "not-a-list"}],
            "removed_task_ids": [],
            "affected_shards": [],
            "prev_page": None,
            "created_at": _TS,
        },
        budget=storage.PageBudget(max_items=64, max_bytes=65536),
    )
    with proj.locks.shared(proj.locks.schema_key()), proj.locks.exclusive(proj.locks.dependency_graph_key()):
        latest = dep_cell.read_latest(ensure_durable=True)
        assert isinstance(latest, storage.CellReadPresent)
        payload = {
            "schema_format": 7,
            "kind": "dependency_graph",
            "graph_rev": latest.snapshot.rev + 1,
            "latest_tx_ref": None,
            "unmaterialized_tx_refs": [
                {
                    "graph_rev": 98,
                    "tx_id": "tx-bad-item",
                    "tx_ref": f"tx/{bad_item_path.name}",
                    "tx_digest": bad_item_receipt.sha256,
                }
            ],
            "edge_shards": {},
            "updated_at": _TS,
        }
        target_rev = latest.snapshot.rev + 1
        assert isinstance(
            dep_cell.cas_publish(
                latest.snapshot.rev,
                payload,
                tx_id="tx-bad-item-head",
                commit_nonce="e" * 32,
                causal_chain_verifier=lambda head_rev, _tx, n, _t=target_rev: dep_cell.verify_hash_chain_membership(
                    head_rev, _t, n
                ),
                expected_incarnation=latest.snapshot.cell_incarnation,
            ),
            storage.Won,
        )
    assert claim_svc._has_unmaterialized_dependency_edit(task_a) is True


def test_p1_2_multipage_tx_head_conflict_on_earlier_page_mismatch(tmp_path: Path) -> None:
    """T1-P1-2: Multi-page tx with identical head chunk but conflicting earlier page raises via _write_tx_record."""
    from qqtools.plugins.qexp.project.dependency_graph import _shard_name

    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")
    q_id = _submit(proj, cli_actor, _make_item(command=("echo", "Q")), idem_key="sub-q")

    # Build a 2-page tx (>64 tasks) with identical head chunk and conflicting earlier page.
    many_tasks = {f"00000000{i:04d}": (p_id,) for i in range(65)}
    many_tasks[d_id.value] = (p_id,)
    # Construct conflicting updates differing only on an earlier page (first sorted key).
    first_key = sorted(many_tasks)[0]
    conflicting_updates = dict(many_tasks)
    conflicting_updates[first_key] = (q_id,)
    shards = sorted({_shard_name(k) for k in many_tasks} | {_shard_name(p_id), _shard_name(q_id)})
    tx_id = _hash_tx_id("sub-dep", "op-p12-multi", "0")
    dep_store = svcs.dependency_graph
    dep_store._write_tx_record(
        graph_rev=1,
        tx_id=tx_id,
        op_kind="submission_edges",
        updates=conflicting_updates,
        removed_task_ids=(),
        affected_shards=shards,
        created_at=_TS,
    )

    with pytest.raises(kernel.ConflictError) as exc_info:
        dep_store._write_tx_record(
            graph_rev=1,
            tx_id=tx_id,
            op_kind="submission_edges",
            updates=many_tasks,
            removed_task_ids=(),
            affected_shards=shards,
            created_at=_TS,
        )
    assert exc_info.value.code == "dependency_tx_head_conflict"


def test_p1_3_nonzero_retry_attempt_returns_original_commit_rev(tmp_path: Path) -> None:
    """T1-P1-3: Restarting register_submission_edges at attempt 0 recovers committed attempt 1 (-r1) at rev 1."""
    from qqtools.plugins.qexp.project.dependency_graph import _retry_tx_id

    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    q_id = _submit(proj, cli_actor, _make_item(command=("echo", "Q")), idem_key="sub-q")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")

    dep_store = svcs.dependency_graph
    base_tx_id = kernel.TxId("sub-dep-p13-base")
    attempt1_tx_id = _retry_tx_id(base_tx_id, 1, prefix="sub")

    # Simulate attempt 1 having committed at graph_rev=1.
    snap1 = dep_store.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=attempt1_tx_id,
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert snap1.graph_rev == 1

    # Advance graph to rev 2 via an unrelated submission.
    snap2 = dep_store.register_submission_edges(
        {q_id: (p_id,)},
        tx_id=kernel.TxId("tx-unrelated-rev2"),
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert snap2.graph_rev == 2

    # Restarting at base_tx_id (attempt 0) recovers original commit at graph_rev=1 without publishing rev 3.
    recovered = dep_store.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=base_tx_id,
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert recovered.graph_rev == 1
    assert dep_store.read_dependency_graph(ensure_durable=True).graph_rev == 2


def test_p1_3_tx_id_factory_replay_recovers_original_commit_rev(tmp_path: Path) -> None:
    """T1-P1-3: Production tx_id_factory path recovers committed attempt 1 at rev 1 even after rev 2."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    q_id = _submit(proj, cli_actor, _make_item(command=("echo", "Q")), idem_key="sub-q")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")

    dep_store = svcs.dependency_graph
    op_id_str = "op-p13-factory"

    def _factory(attempt: int) -> kernel.TxId:
        return _hash_tx_id("sub-dep", op_id_str, str(attempt))

    # Simulate attempt 1 having committed at graph_rev=1.
    snap1 = dep_store.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=_factory(1),
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert snap1.graph_rev == 1

    # Advance graph to rev 2 via an unrelated submission.
    snap2 = dep_store.register_submission_edges(
        {q_id: (p_id,)},
        tx_id=kernel.TxId("tx-unrelated-factory-rev2"),
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
    )
    assert snap2.graph_rev == 2

    # Restarting with production tx_id_factory at attempt 0 recovers original commit at rev 1.
    factory_calls: list[int] = []

    def _counting_factory(attempt: int) -> kernel.TxId:
        factory_calls.append(attempt)
        return _factory(attempt)

    recovered = dep_store.register_submission_edges(
        {d_id: (p_id,)},
        tx_id=_factory(0),
        actor=cli_actor,
        op_kind="submission_edges",
        updated_at=_TS,
        tx_id_factory=_counting_factory,
    )
    assert recovered.graph_rev == 1
    assert dep_store.read_dependency_graph(ensure_durable=True).graph_rev == 2
    assert factory_calls == sorted(set(factory_calls))


def test_p1_3_stale_rev_retry_discovers_concurrent_attempt_2_commit(tmp_path: Path) -> None:
    """T1-P1-3: attempt 0 sees graph_rev=0 while concurrent attempt 2 commits; attempt 1 recovers rev 1."""
    proj, cli_actor, _agent = _setup_store(tmp_path)
    svcs = proj._services()
    p_id = _submit(proj, cli_actor, _make_item(command=("echo", "P")), idem_key="sub-p")
    d_id = _submit(proj, cli_actor, _make_item(command=("echo", "D")), idem_key="sub-d")

    dep_store = svcs.dependency_graph
    op_id_str = "op-p13-stale-attempt2"

    def _factory(attempt: int) -> kernel.TxId:
        return _hash_tx_id("sub-dep", op_id_str, str(attempt))

    orig_read = dep_store.read_dependency_graph
    injected = {"done": False}

    def _inject_attempt2_once(*, ensure_durable: bool = False):
        snap = orig_read(ensure_durable=ensure_durable)
        if not ensure_durable and not injected["done"]:
            injected["done"] = True
            dep_store.read_dependency_graph = orig_read  # type: ignore[method-assign]
            dep_store.register_submission_edges(
                {d_id: (p_id,)},
                tx_id=_factory(2),
                actor=cli_actor,
                op_kind="submission_edges",
                updated_at=_TS,
            )
        return snap

    dep_store.read_dependency_graph = _inject_attempt2_once  # type: ignore[method-assign]
    try:
        recovered = dep_store.register_submission_edges(
            {d_id: (p_id,)},
            tx_id=_factory(0),
            actor=cli_actor,
            op_kind="submission_edges",
            updated_at=_TS,
            tx_id_factory=_factory,
        )
    finally:
        dep_store.read_dependency_graph = orig_read  # type: ignore[method-assign]

    assert injected["done"] is True
    assert recovered.graph_rev == 1
    assert dep_store.read_dependency_graph(ensure_durable=True).graph_rev == 1
