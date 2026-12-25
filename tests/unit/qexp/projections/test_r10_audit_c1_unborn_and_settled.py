"""Regression tests for Round-10 Wave 10 Card C1 (unborn intents, bounded manifest, settlement, supervisor guards)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.execution import reconciliation as _recon
from qqtools.plugins.qexp.execution import supervisor as _sup
from qqtools.plugins.qexp.execution import termination as _tm
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult
from qqtools.plugins.qexp.machine import (
    IssueCleanupReceipt,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
)
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage.cow_pages import CowCandidateBuilder, CowPageStore
from qqtools.plugins.qexp.projections.dependencies import index as _dep_index
from qqtools.plugins.qexp.storage.errors import LockOrderViolationError

_UTC = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
_UTC_STR = "2026-12-25T00:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r10-c1")
_MACHINE_A = kernel.MachineName("m1")
_HOST = kernel.HostId("host-1")
_BOOT = kernel.BootId("00000000-0000-0000-0000-000000000001")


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


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _setup_project(tmp_path: Path):
    durable = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    actor = _actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    pub = _cov.MonotonicProjectionPublisher(
        store,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
    )
    return durable, store, fences, pub, actor


def _bump(
    store: project.ProjectStore,
    actor: kernel.VerifiedActor,
    touch: project.ScopeTouch,
    tx_id: kernel.TxId,
) -> None:
    store.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx_id, updated_at=_UTC), actor=actor)


def _noop_applier(
    manifest: dict | None,
    deltas: tuple[_cov.MonotonicDelta, ...],
    *,
    clear_all_floors: bool,
) -> _cov.LeafApplyResult:
    return _cov.LeafApplyResult(changed=False, view_root=None, view_root_digest=None)


class _NoopLeafApplier:
    def apply_to_leaf(
        self,
        manifest: dict | None,
        deltas: tuple[_cov.MonotonicDelta, ...],
        *,
        clear_all_floors: bool,
    ) -> _cov.LeafApplyResult:
        return _noop_applier(manifest, deltas, clear_all_floors=clear_all_floors)


def test_unborn_group_nonexistent_clears_premature_digest(tmp_path: Path) -> None:
    _, store, fences, pub, actor = _setup_project(tmp_path)
    gname = kernel.GroupName("grp-unborn")
    scope = kernel.ScopeKey(f"ready:group.{gname.value}")
    tx_id = kernel.TxId("tx-grp-unborn-1")
    premature = _digest("premature-group-epoch").value

    _bump(
        store,
        actor,
        project.ScopeTouch(
            scope,
            "group",
            gname.value,
            1,
            "create_group",
            domain_meta_updates={"group_epoch_digest": premature},
        ),
        tx_id,
    )
    before = fences.read_scope_fence(scope, ensure_durable=True)
    assert before is not None and before.domain_meta.get("group_epoch_digest") == premature

    res = pub.reconcile_stalled_pending(scope, actor=actor, applier=_NoopLeafApplier())
    assert len(res) == 1
    assert res[0].action == "noop_monotonic"
    assert store.locks.held_locks() == ()

    after = fences.read_scope_fence(scope, ensure_durable=True)
    assert after is not None
    assert after.pending_empty
    assert "group_epoch_digest" not in after.domain_meta


def test_unborn_group_existing_restores_live_digest(tmp_path: Path) -> None:
    _, store, fences, pub, actor = _setup_project(tmp_path)
    gname = kernel.GroupName("grp-existing")
    cli_actor = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.CLI,
        machine_name=_MACHINE_A,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.CLI),
        runtime_id=None,
        executor_epoch=None,
        registration_generation=None,
    )
    store.create_group(gname, actor=cli_actor, tx_id=kernel.TxId("tx-grp-init"))
    live_group = store.reader.read_group(gname, ensure_durable=True)
    assert live_group is not None
    live_digest = live_group.group_epoch_digest.value

    scope = kernel.ScopeKey(f"ready:group.{gname.value}")
    premature = _digest("premature-group-epoch-2").value
    tx_id = kernel.TxId("tx-grp-unborn-2")
    _bump(
        store,
        actor,
        project.ScopeTouch(
            scope,
            "group",
            gname.value,
            live_group.rev.value + 5,
            "update_group",
            domain_meta_updates={"group_epoch_digest": premature},
        ),
        tx_id,
    )

    res = pub.reconcile_stalled_pending(scope, actor=actor, applier=_NoopLeafApplier())
    assert len(res) == 2
    by_tx = {r.tx_id: r for r in res}
    assert by_tx[tx_id].action == "noop_monotonic"
    after = fences.read_scope_fence(scope, ensure_durable=True)
    assert after is not None
    assert after.pending_empty
    assert after.domain_meta.get("group_epoch_digest") == live_digest


def test_unborn_gather_absent_and_existing_and_leaf(tmp_path: Path) -> None:
    _, store, fences, pub, actor = _setup_project(tmp_path)
    mname = kernel.MachineName("m-gather")
    gather_scope = kernel.ScopeKey(f"ready:gather.{mname.value}")

    # Absent gather slot on non-leaf ready:gather.<machine>:
    # real reader returns rev=0 when absent -> restores gather_rev=0;
    # slot.rev=None clears premature gather_rev.
    tx1 = kernel.TxId("tx-gather-unborn-absent")
    _bump(
        store,
        actor,
        project.ScopeTouch(
            gather_scope,
            "gather",
            mname.value,
            3,
            "gather_commit",
            domain_meta_updates={"gather_rev": 3},
        ),
        tx1,
    )
    res1 = pub.reconcile_stalled_pending(gather_scope, actor=actor)
    assert len(res1) == 1 and res1[0].action == "cleared"
    after1 = fences.read_scope_fence(gather_scope, ensure_durable=True)
    assert after1 is not None and after1.pending_empty
    assert after1.domain_meta.get("gather_rev") == 0

    class _NoneSlot:
        rev = None

    tx1b = kernel.TxId("tx-gather-unborn-none")
    _bump(
        store,
        actor,
        project.ScopeTouch(
            gather_scope,
            "gather",
            mname.value,
            4,
            "gather_commit",
            domain_meta_updates={"gather_rev": 4},
        ),
        tx1b,
    )
    with patch.object(store.reader, "read_gather_slot", return_value=_NoneSlot()):
        res1b = pub.reconcile_stalled_pending(gather_scope, actor=actor)
    assert len(res1b) == 1 and res1b[0].action == "cleared"
    after1b = fences.read_scope_fence(gather_scope, ensure_durable=True)
    assert after1b is not None and after1b.pending_empty
    assert "gather_rev" not in after1b.domain_meta

    # Existing gather slot with rev < min_source_rev restores live gather_rev.
    class _FakeSlot:
        rev = kernel.Revision(2)

    tx2 = kernel.TxId("tx-gather-unborn-existing")
    _bump(
        store,
        actor,
        project.ScopeTouch(
            gather_scope,
            "gather",
            mname.value,
            5,
            "gather_commit",
            domain_meta_updates={"gather_rev": 5},
        ),
        tx2,
    )
    with patch.object(store.reader, "read_gather_slot", return_value=_FakeSlot()):
        res2 = pub.reconcile_stalled_pending(gather_scope, actor=actor)
    assert len(res2) == 1 and res2[0].action == "cleared"
    after2 = fences.read_scope_fence(gather_scope, ensure_durable=True)
    assert after2 is not None and after2.pending_empty
    assert after2.domain_meta.get("gather_rev") == 2

    # On a leaf scope, unborn gather returns skipped_unmaterializable.
    leaf_scope = kernel.ScopeKey("ready:group.grp-leaf")
    tx3 = kernel.TxId("tx-gather-leaf")
    _bump(
        store,
        actor,
        project.ScopeTouch(leaf_scope, "gather", mname.value, 9, "gather_commit"),
        tx3,
    )
    res3 = pub.reconcile_stalled_pending(leaf_scope, actor=actor, applier=_NoopLeafApplier())
    assert len(res3) == 1 and res3[0].action == "skipped_unmaterializable"


def test_unborn_dependency_and_superseded_off_by_one(tmp_path: Path) -> None:
    _, store, fences, pub, actor = _setup_project(tmp_path)
    dep_root = kernel.ScopeKey("dep:graph")
    dep_shard = kernel.ScopeKey(f"dep:{_dep_index.dependency_shard_hex(kernel.TaskId.from_entropy(b'12345678'))}")

    # Unborn on dep:graph clears cleanly with no covered_graph_rev advance.
    tx_unborn_root = kernel.TxId("tx-dep-unborn-root")
    _bump(
        store,
        actor,
        project.ScopeTouch(dep_root, "dependency", "dep:graph", 5, "submit_graph", expected_graph_rev=5),
        tx_unborn_root,
    )
    r_root = pub.reconcile_stalled_pending(dep_root, actor=actor)
    assert len(r_root) == 1 and r_root[0].action == "noop_monotonic"
    f_root = fences.read_scope_fence(dep_root, ensure_durable=True)
    assert f_root is not None and f_root.pending_empty
    assert f_root.domain_meta.get("covered_graph_rev") == 0

    # Unborn on dep:<shard> also clears cleanly.
    tx_unborn_shard = kernel.TxId("tx-dep-unborn-shard")
    _bump(
        store,
        actor,
        project.ScopeTouch(dep_shard, "dependency", dep_shard.value, 5, "submit_graph", expected_graph_rev=5),
        tx_unborn_shard,
    )
    r_shard = pub.reconcile_stalled_pending(dep_shard, actor=actor, applier=_NoopLeafApplier())
    assert len(r_shard) == 1 and r_shard[0].action == "noop_monotonic"
    f_shard = fences.read_scope_fence(dep_shard, ensure_durable=True)
    assert f_shard is not None and f_shard.pending_empty

    # Off-by-one: expected_graph_rev == graph.graph_rev (both 0 or G) clears on dep:graph,
    # and returns skipped_unmaterializable on leaf dep:<shard> without dependency_delta_builder.
    live_graph = store.reader.read_dependency_graph(ensure_durable=True)
    tx_sup_root = kernel.TxId("tx-dep-sup-root")
    _bump(
        store,
        actor,
        project.ScopeTouch(
            dep_root,
            "dependency",
            "dep:graph",
            live_graph.graph_rev + 1,
            "submit_graph",
            expected_graph_rev=live_graph.graph_rev,
        ),
        tx_sup_root,
    )
    r_sup_root = pub.reconcile_stalled_pending(dep_root, actor=actor)
    assert len(r_sup_root) == 1 and r_sup_root[0].action == "noop_monotonic"

    tx_sup_shard = kernel.TxId("tx-dep-sup-shard")
    _bump(
        store,
        actor,
        project.ScopeTouch(
            dep_shard,
            "dependency",
            dep_shard.value,
            live_graph.graph_rev + 1,
            "submit_graph",
            expected_graph_rev=live_graph.graph_rev,
        ),
        tx_sup_shard,
    )
    r_sup_shard = pub.reconcile_stalled_pending(dep_shard, actor=actor, applier=_NoopLeafApplier())
    assert len(r_sup_shard) == 1 and r_sup_shard[0].action == "skipped_unmaterializable"


def test_dependency_wakeup_not_misrouted_as_graph_tx(tmp_path: Path) -> None:
    _, store, _, pub, actor = _setup_project(tmp_path)
    scope = kernel.ScopeKey("ready:group.grp-wake")
    tid = kernel.TaskId.from_entropy(b"wakeup01")
    tx_id = kernel.TxId("wake-tx-1")
    _bump(
        store,
        actor,
        project.ScopeTouch(scope, "dependency", tid.value, 1, "dependency_wakeup"),
        tx_id,
    )
    with patch.object(
        store.reader, "read_dependency_graph", side_effect=AssertionError("must not read dependency graph")
    ):
        res = pub.reconcile_stalled_pending(scope, actor=actor, applier=_NoopLeafApplier())
    assert len(res) == 1
    assert res[0].action == "skipped_unmaterializable"


def test_publish_candidate_rebuild_uses_bounded_manifest_read(tmp_path: Path) -> None:
    durable, store, fences, pub, actor = _setup_project(tmp_path)
    scope = kernel.ScopeKey("dep:00")
    cow = CowPageStore(
        _cov.default_leaf_base_dir(store.layout, scope),
        project_id=_PROJECT_ID,
        domain="dependency",
        scope_key=scope,
        storage=durable,
    )
    ev = fences.capture_scope_evidence((scope,), ensure_durable=True)[0]
    builder = CowCandidateBuilder(cow)
    cand = builder.begin(
        candidate_gen="cand-c1-01",
        incarnation="inc-c1-01",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=ev.rev,
    )
    cand = builder.finalize_manifest(cand).state

    # Budget is well under COW_MANIFEST_MAX_BYTES (65_536), so default unbounded read would fail.
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=16,
            operations_limit=32,
            bytes_limit=16_384,
            soft_deadline_ms=5_000,
            initial_batch_size=4,
        ),
        clock_ns=_clock,
    )
    res = pub.publish_candidate_rebuild(
        scope,
        cand,
        expected_evidence=ev,
        covered_rev=1,
        actor=actor,
        budget=budget,
    )
    assert res.scope_key == scope
    assert res.view_root == cand.manifest_path


@pytest.mark.parametrize("proof_kind", ["task_cleaned_tombstone", "terminal_attempt", "proven_no_effect"])
def test_unstarted_auth_pending_settled_issues_cleanup_receipt(proof_kind: str) -> None:
    tid = kernel.TaskId.from_entropy(b"settle01")
    aid = kernel.AttemptId(task_id=tid, attempt_number=1)
    acq = kernel.AcquisitionId("acq-unstarted-1")
    ident = ResponsibilityIdentity(
        runtime_id=kernel.RuntimeId("a" * 64),
        project_id=_PROJECT_ID,
        shared_root="/tmp/shared",
        machine_name=_MACHINE_A,
        binding_generation=kernel.Incarnation("bind-1"),
        task_id=tid,
        group_name=kernel.GroupName("grp-1"),
        attempt_id=aid,
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
    )
    rec = LocalResponsibilityRecord(
        schema_version=2,
        rev=3,
        acquisition_id=acq,
        state=LocalResponsibilityState.SHARED_SETTLED,
        identity=ident,
        resources=ResponsibilityResources(
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=None,
            group_worker_set_epoch=0,
            worker_state_epoch=0,
        ),
        send_gate=ResponsibilitySendGate(),
        execution=ResponsibilityExecution(
            local_exit_proof={"unstarted_closed": True},
            local_exited_at=_UTC_STR,
        ),
        settlement=ResponsibilitySettlement(
            shared_proof_kind=proof_kind,
            shared_proof_ref=f"proof:{proof_kind}",
            shared_proof_digest=_digest(proof_kind),
            shared_settled_at=_UTC_STR,
        ),
        capacity_held=False,
        cleanup_receipt=None,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    plan = _recon.plan_attempt_reconciliation(
        rec,
        evidence=_recon.EvidenceBundle(evidence_dir_readable=True, missing_files_proven_enoent=True),
        wrapper_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, kernel.ReasonRef("execution", "process_absent"), "exited_absent"
        ),
        pgid_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, kernel.ReasonRef("execution", "process_absent"), "exited_absent"
        ),
        shared_obs=_recon.SharedAttemptObservation(observed=True, shared_settled=True, launch_consumed=True),
        handoff_active=False,
        now_utc=_UTC_STR,
        capabilities=kernel.PrincipalCapabilities.MUTATE_CAPACITY | kernel.PrincipalCapabilities.CLEANUP_RECEIPT,
        local_host_scope=(_HOST, _BOOT),
    )
    assert any(
        isinstance(act, _recon.SubmitResponsibilityTransition) and isinstance(act.transition, IssueCleanupReceipt)
        for act in plan.actions
    )


def test_supervisor_reraises_lock_order_violation(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    durable = storage.DurableStore()
    sup = _sup.AttemptSupervisor(
        machine_root=tmp_path / "machine" / ".qexp",
        instance_id=kernel.InstanceId("1" * 32),
        capabilities=kernel.PrincipalCapabilities.MUTATE_CAPACITY | kernel.PrincipalCapabilities.SEND_SIGNAL,
        responsibilities=MagicMock(),
        sync_sink=MagicMock(),
        storage=durable,
    )
    tid = kernel.TaskId.from_entropy(b"suplock1")
    aid = kernel.AttemptId(task_id=tid, attempt_number=1)
    act = _recon.CreateOrAdvanceTermination(
        project_id=_PROJECT_ID,
        binding_gen=kernel.Incarnation("bind-1"),
        acquisition_id=kernel.AcquisitionId("acq-sup-1"),
        task_id=tid,
        attempt_id=aid,
        fencing_token=kernel.FencingToken(1),
        cause="shared_terminate_running",
        process_identity=None,
        decision_id="term-" + "0" * 48,
        mark_shared_committed=True,
    )
    with (
        patch.object(_tm, "mark_termination_shared_committed", side_effect=LockOrderViolationError("bad rank")),
        pytest.raises(LockOrderViolationError, match="bad rank"),
    ):
        sup._exec_termination(act, allow_local=True)
