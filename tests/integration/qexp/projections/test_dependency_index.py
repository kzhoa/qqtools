"""Integration tests for ``qexp_v2.projections.dependencies`` (G2-PR03)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.dependency_graph import DependencyEditRequest, DependencyGraphStore
from qqtools.plugins.qexp.project.layout import DEPENDENCY_SHARD_COUNT, ready_owner_scope_key
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import (
    COW_PAGE_MAX_BYTES,
    CoverageState,
    MonotonicDelta,
    ProjectionUnavailableError,
    default_leaf_base_dir,
)
from qqtools.plugins.qexp.projections.dependencies import (
    DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT,
    DEPENDENCY_PAGE_MAX_BYTES,
    DEPENDENCY_PAGE_MAX_ENTRIES,
    DependencyIndex,
    DependencyReverseEntry,
    dependency_shard_hex,
    dependency_shard_scope_key,
)
from qqtools.plugins.qexp.projections.dependencies.index import DependencyRebuildCursor

_UTC = datetime(2026, 12, 21, 17, 30, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T17:30:00Z"
_PROJECT_ID = kernel.ProjectId("proj-dep-idx")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_GROUP = kernel.GroupName("train-grp")
_RUNTIME_ID = kernel.RuntimeId("a" * 64)
_DEP_GRAPH_SCOPE = kernel.ScopeKey("dep:graph")


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_MACHINE_A,
        capabilities=caps,
        runtime_id=_RUNTIME_ID if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _setup_env(
    tmp_path: Path,
) -> tuple[
    project.ProjectLayout,
    storage.DurableStore,
    project.ProjectStore,
    TaskCellStore,
    ProjectTx,
    DependencyGraphStore,
    DependencyIndex,
]:
    store = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    proj_store = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj_store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = proj_store.layout
    locks = proj_store.locks
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=locks)
    task_store = TaskCellStore(layout, storage=store, locks=locks)
    ptx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    dep_graph = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=store,
        locks=locks,
        task_store=task_store,
        project_tx=ptx,
    )
    dep_index = DependencyIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        project_store=proj_store,
    )
    return layout, store, proj_store, task_store, ptx, dep_graph, dep_index


def _put_task(
    task_store: TaskCellStore,
    project_tx: ProjectTx,
    task_id: kernel.TaskId,
    *,
    group_name: kernel.GroupName | None = None,
    machine: kernel.MachineName | None = _MACHINE_A,
    phase: str = "queued",
    depends_on: tuple[kernel.TaskId, ...] = (),
    dependency_graph_rev: int = 0,
) -> TaskAggregate:
    if group_name is not None:
        placement = kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
    else:
        assert machine is not None
        placement = kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(machine,))
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=group_name,
        phase=phase,  # type: ignore[arg-type]
        placement=placement,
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
        depends_on_task_ids=tuple(sorted(depends_on)),
        dependency_graph_rev=dependency_graph_rev,
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res = task_store.publish_task_via_tx(
        project_tx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"seed-{task_id.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _bump_scope(
    proj_store: project.ProjectStore,
    scope_key: kernel.ScopeKey,
    tx_name: str,
    *,
    min_source_rev: int = 1,
    expected_graph_rev: int | None = None,
) -> project.ScopeFenceSnapshot:
    tx_id = kernel.TxId(tx_name)
    touch = project.ScopeTouch(
        scope_key=scope_key,
        entity_kind="dependency",
        subject_id=scope_key.value,
        min_source_rev=min_source_rev,
        expected_graph_rev=expected_graph_rev,
        op_kind="edit_dependencies",
    )
    snaps = proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(touches=(touch,), tx_id=tx_id, updated_at=_UTC),
        actor=_actor(),
    )
    snap = next((item for item in snaps if item.scope_key == scope_key), None)
    assert snap is not None
    return snap


def _mark_dep_graph_clean(
    proj_store: project.ProjectStore,
    *,
    graph_rev: int,
    tx_name: str = "dep-graph-clean",
) -> project.ScopeFenceSnapshot:
    current = proj_store.reader.read_scope_fence(_DEP_GRAPH_SCOPE, ensure_durable=True)
    expected_rev = kernel.ExpectedRevision(kernel.Revision(0 if current is None else current.rev.value))
    covered_rev = (0 if current is None else current.rev.value) + 1
    clear_ids: tuple[kernel.TxId, ...] = ()
    if current is not None:
        clear_ids = tuple(intent.tx_id for intent in current.pending.values())
    with proj_store.locks.shared(proj_store.locks.schema_key(), create=False):
        with proj_store.locks.exclusive(proj_store.locks.scope_key(_DEP_GRAPH_SCOPE)):
            return proj_store.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=_DEP_GRAPH_SCOPE,
                    expected_rev=expected_rev,
                    tx_id=kernel.TxId(tx_name),
                    covered_rev=covered_rev,
                    domain_meta={"covered_graph_rev": graph_rev},
                    clear_tx_ids=clear_ids,
                    updated_at=_UTC,
                ),
                actor=_actor(),
            )


def _reverse_delta(
    tx_name: str,
    prereq: kernel.TaskId,
    *,
    graph_rev: int,
    task_rev: int,
    deps: tuple[kernel.TaskId, ...] = (),
    tombstone_bit: int = 0,
    op: str = "upsert",
) -> MonotonicDelta:
    if op == "delete":
        return MonotonicDelta(
            tx_id=kernel.TxId(tx_name),
            entity_id=prereq.value,
            source_rev=(graph_rev, task_rev, tombstone_bit),
            op="delete",
            tombstone_bit=tombstone_bit,  # type: ignore[arg-type]
        )
    entry = DependencyReverseEntry(
        prereq_task_id=prereq,
        source_graph_rev=graph_rev,
        source_task_rev=task_rev,
        tombstone_bit=0,
        dependent_task_ids=deps,
    )
    return MonotonicDelta(
        tx_id=kernel.TxId(tx_name),
        entity_id=prereq.value,
        source_rev=(graph_rev, task_rev, 0),
        op="upsert",
        tombstone_bit=0,
        payload=entry.to_dict(),
    )


def test_16_shard_determinism_across_hash_seeds() -> None:
    sample_ids = [_task_id(idx) for idx in range(1, 201)]
    expected = [dependency_shard_hex(tid) for tid in sample_ids]
    assert all(len(hx) == 2 and 0 <= int(hx, 16) < DEPENDENCY_SHARD_COUNT for hx in expected)
    assert len(set(expected)) == DEPENDENCY_SHARD_COUNT
    for tid, hx in zip(sample_ids, expected, strict=True):
        assert int(hx, 16) == kernel.stable_shard_index(tid.value, DEPENDENCY_SHARD_COUNT)
        assert dependency_shard_scope_key(tid) == kernel.ScopeKey(f"dep:{hx}")
        assert dependency_shard_scope_key(tid) == project.dependency_shard_scope_key(tid)

    script = (
        "from qqtools.plugins.qexp import kernel\n"
        "from qqtools.plugins.qexp.projections.dependencies import dependency_shard_hex\n"
        "ids = [kernel.TaskId.from_entropy(i.to_bytes(8, 'big')) for i in range(1, 201)]\n"
        "print(','.join(dependency_shard_hex(t) for t in ids))\n"
    )
    for seed in ("1", "42", "99999"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
        assert proc.stdout.strip().split(",") == expected


def test_monotonic_publish_and_resolve_wakeup_targets_readonly(tmp_path: Path) -> None:
    layout, store, proj_store, task_store, ptx, _dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(10)
    dep_a = _task_id(11)
    dep_b = _task_id(12)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a, machine=_MACHINE_B)
    _put_task(task_store, ptx, dep_b, group_name=_GROUP)

    shard_scope = dependency_shard_scope_key(prereq)
    actor = _actor()
    _mark_dep_graph_clean(proj_store, graph_rev=0)

    # First publish newer (graph=0, task=3, 0), then stale (graph=0, task=2, 0) while both pending.
    _bump_scope(proj_store, shard_scope, "tx-v3", min_source_rev=0)
    _bump_scope(proj_store, shard_scope, "tx-v2", min_source_rev=0)

    out_new = dep_index.apply_graph_delta(
        shard_scope,
        kernel.TxId("tx-v3"),
        (_reverse_delta("tx-v3", prereq, graph_rev=0, task_rev=3, deps=(dep_b, dep_a)),),
        covered_graph_rev=0,
        actor=actor,
    )
    assert out_new == "published"

    out_stale = dep_index.apply_graph_delta(
        shard_scope,
        kernel.TxId("tx-v2"),
        (_reverse_delta("tx-v2", prereq, graph_rev=0, task_rev=2, deps=(dep_a,)),),
        covered_graph_rev=0,
        actor=actor,
    )
    assert out_stale == "noop_monotonic"

    with storage.read_only_guard("test_wakeup_readonly"):
        targets = dep_index.resolve_wakeup_targets(prereq)

    assert not targets.fallback_bump_catalog
    assert targets.coverage.state is CoverageState.VERIFIED
    assert targets.coverage.verdict is kernel.ProofVerdict.VERIFIED
    assert targets.dependent_task_ids == tuple(sorted((dep_a, dep_b)))
    expected_scopes = tuple(
        sorted(
            (
                ready_owner_scope_key(kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_B,))),
                ready_owner_scope_key(kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP), group_name=_GROUP),
            )
        )
    )
    assert targets.ready_scope_keys == expected_scopes

    # Tombstone tie-breaker (0, 3, 1) suppresses (0, 3, 0) and clears all floors when pending empties.
    # The final tx-resurrect returns "published" only because clear_all_floors=True clears deletion_floors.
    _bump_scope(proj_store, shard_scope, "tx-del", min_source_rev=0)
    _bump_scope(proj_store, shard_scope, "tx-resurrect", min_source_rev=0)
    assert (
        dep_index.apply_graph_delta(
            shard_scope,
            kernel.TxId("tx-del"),
            (_reverse_delta("tx-del", prereq, graph_rev=0, task_rev=3, tombstone_bit=1, op="delete"),),
            covered_graph_rev=0,
            actor=actor,
        )
        == "published"
    )
    assert dep_index.apply_graph_delta(
        shard_scope,
        kernel.TxId("tx-resurrect"),
        (_reverse_delta("tx-resurrect", prereq, graph_rev=0, task_rev=3, deps=(dep_a,)),),
        covered_graph_rev=0,
        actor=actor,
    ) in ("published", "noop_monotonic")
    fence = proj_store.reader.read_scope_fence(shard_scope, ensure_durable=True)
    assert fence is not None and fence.pending_empty and fence.view_root is not None
    cow = default_leaf_base_dir(layout, shard_scope)
    manifest = storage.StrictJsonCodec().decode_object(
        store.read_bytes_limited(cow / fence.view_root, max_bytes=65_536, record_type="cow_manifest"),
        max_bytes=65_536,
        record_type="cow_manifest",
    )
    assert manifest["deletion_floors"] == {}
    with storage.read_only_guard("test_wakeup_after_delete"):
        after_del = dep_index.resolve_wakeup_targets(prereq)
    assert not after_del.fallback_bump_catalog
    assert after_del.dependent_task_ids == ()
    assert after_del.ready_scope_keys == ()


def test_dirty_corrupt_missing_lock_and_unreadable_dep_fallback(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, _ptx, _dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(20)
    missing_dep = _task_id(21)
    shard_scope = dependency_shard_scope_key(prereq)
    actor = _actor()
    _mark_dep_graph_clean(proj_store, graph_rev=0)

    # 1. Dirty/pending shard -> fallback_bump_catalog=True with explicit CoverageEnvelope.
    _bump_scope(proj_store, shard_scope, "tx-dirty", min_source_rev=0)
    with storage.read_only_guard("test_wakeup_dirty"):
        dirty_targets = dep_index.resolve_wakeup_targets(prereq)
    assert dirty_targets.fallback_bump_catalog is True
    assert dirty_targets.dependent_task_ids == ()
    assert dirty_targets.ready_scope_keys == ()
    assert dirty_targets.coverage.state is CoverageState.INCOMPLETE
    assert dirty_targets.coverage.verdict is kernel.ProofVerdict.INCOMPLETE

    # 2. Publish an entry referencing a missing (non-tombstoned) dependent -> fallback_bump_catalog=True.
    dep_index.apply_graph_delta(
        shard_scope,
        kernel.TxId("tx-dirty"),
        (_reverse_delta("tx-dirty", prereq, graph_rev=0, task_rev=1, deps=(missing_dep,)),),
        covered_graph_rev=0,
        actor=actor,
    )
    with storage.read_only_guard("test_wakeup_missing_dep"):
        unresolvable = dep_index.resolve_wakeup_targets(prereq)
    assert unresolvable.fallback_bump_catalog is True
    assert unresolvable.dependent_task_ids == (missing_dep,)
    assert unresolvable.ready_scope_keys == ()

    # 3. Corrupt shard page file -> fallback_bump_catalog=True with CORRUPT verdict.
    leaf_dir = default_leaf_base_dir(layout, shard_scope)
    page_files = sorted((leaf_dir / "pages").glob("p*.json"))
    assert page_files
    page_files[0].write_bytes(b"{corrupt")
    with storage.read_only_guard("test_wakeup_corrupt"):
        corrupt_targets = dep_index.resolve_wakeup_targets(prereq)
    assert corrupt_targets.fallback_bump_catalog is True
    assert corrupt_targets.dependent_task_ids == ()
    assert corrupt_targets.coverage.state is CoverageState.UNVERIFIED
    assert corrupt_targets.coverage.verdict is kernel.ProofVerdict.CORRUPT

    # 4. Missing shard lock file under read_only_guard -> zero creation, fallback_bump_catalog=True.
    lock_path = layout.scope_lock_file(shard_scope)
    lock_path.unlink()
    with storage.read_only_guard("test_wakeup_missing_lock"):
        missing_lock_targets = dep_index.resolve_wakeup_targets(prereq)
    assert not lock_path.exists()
    assert missing_lock_targets.fallback_bump_catalog is True
    assert missing_lock_targets.coverage.state is CoverageState.UNVERIFIED


def test_high_out_degree_overflow_page_round_trip(tmp_path: Path) -> None:
    layout, store, proj_store, task_store, ptx, _dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(100)
    dep_ids = tuple(sorted(_task_id(1000 + i) for i in range(300)))
    assert len(dep_ids) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT

    _put_task(task_store, ptx, prereq)
    for dep_id in dep_ids:
        _put_task(task_store, ptx, dep_id, depends_on=(prereq,), dependency_graph_rev=0)

    shard_scope = dependency_shard_scope_key(prereq)
    _mark_dep_graph_clean(proj_store, graph_rev=0)
    _bump_scope(proj_store, shard_scope, "tx-overflow", min_source_rev=0)

    assert (
        dep_index.apply_graph_delta(
            shard_scope,
            kernel.TxId("tx-overflow"),
            (_reverse_delta("tx-overflow", prereq, graph_rev=0, task_rev=1, deps=dep_ids),),
            covered_graph_rev=0,
            actor=_actor(),
        )
        == "published"
    )

    leaf_dir = default_leaf_base_dir(layout, shard_scope)
    regular_pages = sorted((leaf_dir / "pages").glob("p*.json"))
    overflow_pages = sorted((leaf_dir / "pages").glob(f"dep_overflow.{prereq.value}.r*.json"))
    assert len(regular_pages) == 1
    assert len(overflow_pages) == 1
    assert regular_pages[0].stat().st_size <= DEPENDENCY_PAGE_MAX_BYTES
    assert overflow_pages[0].stat().st_size <= COW_PAGE_MAX_BYTES

    codec = storage.StrictJsonCodec()
    reg_doc = codec.decode_object(
        store.read_bytes_limited(regular_pages[0], max_bytes=DEPENDENCY_PAGE_MAX_BYTES, record_type="cow_page"),
        max_bytes=DEPENDENCY_PAGE_MAX_BYTES,
        record_type="cow_page",
    )
    assert len(reg_doc["entries"]) <= DEPENDENCY_PAGE_MAX_ENTRIES
    assert reg_doc["entries"][0]["dependent_task_ids"] == []
    assert reg_doc["entries"][0]["overflow_page_rel"] == f"pages/{overflow_pages[0].name}"

    with storage.read_only_guard("test_overflow_wakeup"):
        targets = dep_index.resolve_wakeup_targets(prereq)
    assert not targets.fallback_bump_catalog
    assert targets.dependent_task_ids == dep_ids
    assert targets.ready_scope_keys == (
        ready_owner_scope_key(kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,))),
    )

    with ExitStack() as stack:
        stack.enter_context(proj_store.locks.shared(proj_store.locks.schema_key(), create=False))
        stack.enter_context(proj_store.locks.exclusive(proj_store.locks.dependency_graph_key()))
        live = dep_index.prove_dependents_for_cleanup(prereq)
    assert live == dep_ids


def test_prove_dependents_for_cleanup_locks_staleness_and_live_check(tmp_path: Path) -> None:
    layout, store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq_live = _task_id(200)
    prereq_zero = _task_id(201)
    dep_live = _task_id(202)
    dep_cleaned = _task_id(203)
    _put_task(task_store, ptx, prereq_live)
    _put_task(task_store, ptx, prereq_zero)
    _put_task(task_store, ptx, dep_live)
    _put_task(task_store, ptx, dep_cleaned)

    # 1. Must reject when caller does NOT hold DEPENDENCY_GRAPH(30).
    with pytest.raises(storage.LockOrderViolationError):
        dep_index.prove_dependents_for_cleanup(prereq_live)

    actor = _actor(kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dep_live, depends_on_task_ids=(prereq_live,)),
        actor=actor,
    )
    dec = dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dep_cleaned, depends_on_task_ids=(prereq_live,)),
        actor=actor,
    )
    graph_rev = dec.graph_rev.value

    # 2. Unverified/pending dep:graph -> raises ProjectionUnavailableError.
    with ExitStack() as stack:
        stack.enter_context(proj_store.locks.shared(proj_store.locks.schema_key(), create=False))
        stack.enter_context(proj_store.locks.exclusive(proj_store.locks.dependency_graph_key()))
        with pytest.raises(ProjectionUnavailableError):
            dep_index.prove_dependents_for_cleanup(prereq_live)

    # Mark dep:graph clean, rebuild shard for prereq_live and prereq_zero.
    _mark_dep_graph_clean(proj_store, graph_rev=graph_rev)
    shard_live = dependency_shard_hex(prereq_live)
    shard_zero = dependency_shard_hex(prereq_zero)

    # 3. Rebuild prereq_live shard stale (covered_graph_rev=0 < graph_rev) -> raises ProjectionUnavailableError.
    _bump_scope(proj_store, kernel.ScopeKey(f"dep:{shard_live}"), "tx-stale-rev", min_source_rev=0)
    dep_index.apply_graph_delta(
        kernel.ScopeKey(f"dep:{shard_live}"),
        kernel.TxId("tx-stale-rev"),
        (_reverse_delta("tx-stale-rev", prereq_live, graph_rev=0, task_rev=1, deps=(dep_live,)),),
        covered_graph_rev=0,
        actor=_actor(),
    )
    # Clear any remaining pending intents from edit_dependencies so scope fence is clean but covered_graph_rev is behind.
    dep_index.rebuild_shard(
        shard_live,
        actor=_actor(),
        graph_snapshot=project.DependencyGraphSnapshot(graph_rev=0),
    )
    with ExitStack() as stack:
        stack.enter_context(proj_store.locks.shared(proj_store.locks.schema_key(), create=False))
        stack.enter_context(proj_store.locks.exclusive(proj_store.locks.dependency_graph_key()))
        with pytest.raises(ProjectionUnavailableError):
            dep_index.prove_dependents_for_cleanup(prereq_live)

    # 4. Rebuild current shards; simulate tombstoning dep_cleaned while still listed in index.
    dep_index.rebuild_shard(shard_live, actor=_actor())
    if shard_zero != shard_live:
        dep_index.rebuild_shard(shard_zero, actor=_actor())

    # Write tombstone for dep_cleaned so live re-verification filters it out.
    tombstone = TaskTombstone(
        task_id=dep_cleaned,
        cleanup_obligation_id=kernel.OperationId("op-clean-dep"),
        cleaned_at=_UTC_STR,
        cleaned_by_machine=_MACHINE_A,
        final_task_rev=kernel.Revision(2),
        required_machines=(_MACHINE_A,),
        last_attempt_number=0,
        fencing_epoch=0,
    )
    store.create_if_absent_json(layout.tombstone_file(dep_cleaned), tombstone.to_dict(), max_bytes=8_192)

    with ExitStack() as stack:
        stack.enter_context(proj_store.locks.shared(proj_store.locks.schema_key(), create=False))
        stack.enter_context(proj_store.locks.exclusive(proj_store.locks.dependency_graph_key()))
        assert dep_index.prove_dependents_for_cleanup(prereq_live) == (dep_live,)
        assert dep_index.prove_dependents_for_cleanup(prereq_zero) == ()


def test_rebuild_shard_new_incarnation_and_health_readonly(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(300)
    dep_a = _task_id(301)
    dep_b = _task_id(302)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)
    _put_task(task_store, ptx, dep_b)

    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli)
    dec = dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dep_b, depends_on_task_ids=(prereq,)), actor=actor_cli
    )
    _mark_dep_graph_clean(proj_store, graph_rev=dec.graph_rev.value)

    hx = dependency_shard_hex(prereq)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    before_fence = proj_store.reader.read_scope_fence(scope_key, ensure_durable=True)
    old_incarnation = None if before_fence is None else before_fence.scope_incarnation

    # Health is unhealthy before rebuild (pending intents from edit_dependencies).
    with storage.read_only_guard("test_health_before_rebuild"):
        unhealthy = dep_index.check_health_readonly(hx)
    assert len(unhealthy) == 1
    assert unhealthy[0].scope_key == scope_key
    assert unhealthy[0].healthy is False

    rebuilt = dep_index.rebuild_shard(hx, actor=_actor())
    assert rebuilt.scope_key == scope_key
    assert rebuilt.scope_incarnation != old_incarnation
    assert rebuilt.view_root is not None
    # Deterministic rebuild from the same authoritative graph produces identical incarnation.
    rebuilt_again = dep_index.rebuild_shard(hx, actor=_actor())
    assert rebuilt_again.scope_incarnation == rebuilt.scope_incarnation
    rebuilt = rebuilt_again

    with storage.read_only_guard("test_health_after_rebuild"):
        health = dep_index.check_health_readonly(hx)
        targets = dep_index.resolve_wakeup_targets(prereq)
    assert len(health) == 1
    assert health[0].healthy is True
    assert health[0].covered_graph_rev == dec.graph_rev.value
    assert health[0].entry_count == 1
    assert health[0].coverage.state is CoverageState.VERIFIED
    assert not targets.fallback_bump_catalog
    assert targets.dependent_task_ids == tuple(sorted((dep_a, dep_b)))

    # Corrupting shard manifest turns check_health_readonly unhealthy without raising.
    manifest_path = default_leaf_base_dir(layout, scope_key) / rebuilt.view_root
    manifest_path.write_bytes(b"{bad")
    with storage.read_only_guard("test_health_corrupt"):
        corrupt_health = dep_index.check_health_readonly(hx)
    assert corrupt_health[0].healthy is False
    assert corrupt_health[0].coverage.verdict is kernel.ProofVerdict.CORRUPT


def _find_tasks_in_diff_shards(seed_start: int, count: int) -> list[kernel.TaskId]:
    """Return ``count`` task IDs that each map to a distinct dependency shard."""
    seen: set[str] = set()
    picked: list[kernel.TaskId] = []
    seed = seed_start
    while len(picked) < count:
        tid = _task_id(seed)
        seed += 1
        hx = dependency_shard_hex(tid)
        if hx not in seen:
            seen.add(hx)
            picked.append(tid)
    return picked


def _turn_budget(ops: int = 12, max_bytes: int = 256 * 1024) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=64,
            operations_limit=ops,
            bytes_limit=max_bytes,
            soft_deadline_ms=10_000,
        ),
        clock_ns=time.monotonic_ns,
    )


def test_rebuild_shard_step_multi_turn_resumable_and_parity(tmp_path: Path) -> None:
    layout, store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(500)
    hx = dependency_shard_hex(prereq)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    # Pick dependents in distinct forward-edge shards so merge phase runs.
    dep_a, dep_b, dep_c, dep_dead = _find_tasks_in_diff_shards(600, 4)
    _put_task(task_store, ptx, prereq)
    for dep in (dep_a, dep_b, dep_c, dep_dead):
        _put_task(task_store, ptx, dep)

    actor_cli = _actor(kernel.PrincipalKind.CLI)
    for dep in (dep_a, dep_b, dep_c, dep_dead):
        dec = dep_graph.edit_dependencies(
            DependencyEditRequest(task_id=dep, depends_on_task_ids=(prereq,)), actor=actor_cli
        )
    _mark_dep_graph_clean(proj_store, graph_rev=dec.graph_rev.value)

    # Tombstone dep_dead after edge registration so rebuild must filter it out.
    tombstone = TaskTombstone(
        task_id=dep_dead,
        cleanup_obligation_id=kernel.OperationId("op-clean-dead"),
        cleaned_at=_UTC_STR,
        cleaned_by_machine=_MACHINE_A,
        final_task_rev=kernel.Revision(2),
        required_machines=(_MACHINE_A,),
        last_attempt_number=0,
        fencing_epoch=0,
    )
    store.create_if_absent_json(layout.tombstone_file(dep_dead), tombstone.to_dict(), max_bytes=8_192)

    actor = _actor()
    cursor: DependencyRebuildCursor | None = None
    seen_phases: list[str] = []
    max_cursor_bytes = 0
    turns = 0

    while True:
        turns += 1
        assert turns <= 40, f"rebuild_shard_step failed to converge; phases={seen_phases}"
        step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor)
        if step.status == "published":
            assert step.cursor is None
            assert step.result is not None
            break
        assert step.status == "in_progress", f"Unexpected step status: {step}"
        assert step.cursor is not None
        seen_phases.append(step.cursor.phase)
        # Round-trip cursor through JSON to prove stateless cross-turn resumability & O(1) size.
        encoded = json.dumps(step.cursor.to_dict(), sort_keys=True)
        max_cursor_bytes = max(max_cursor_bytes, len(encoded.encode("utf-8")))
        cursor = DependencyRebuildCursor.from_dict(json.loads(encoded))
        # Partial candidate must remain invisible to read-only readers before publish.
        with storage.read_only_guard("test_partial_candidate_invisible"):
            mid_health = dep_index.check_health_readonly(hx)
        assert mid_health[0].healthy is False

    assert turns >= 5
    assert max_cursor_bytes < 4_096
    assert "merge" in seen_phases
    assert "emit_pages" in seen_phases
    assert "finalize" in seen_phases
    assert "publish" in seen_phases

    expected_deps = tuple(sorted((dep_a, dep_b, dep_c)))
    with storage.read_only_guard("test_after_step_rebuild"):
        health = dep_index.check_health_readonly(hx)
        targets = dep_index.resolve_wakeup_targets(prereq)
    assert health[0].healthy is True
    assert health[0].covered_graph_rev == dec.graph_rev.value
    assert health[0].entry_count == 1
    assert not targets.fallback_bump_catalog
    assert targets.dependent_task_ids == expected_deps

    # Parity check against monolithic rebuild_shard().
    dep_index.rebuild_shard(hx, actor=actor)
    with storage.read_only_guard("test_parity_monolithic"):
        mono_targets = dep_index.resolve_wakeup_targets(prereq)
    assert mono_targets.dependent_task_ids == targets.dependent_task_ids
    assert mono_targets.ready_scope_keys == targets.ready_scope_keys
    assert scope_key == health[0].scope_key


def test_rebuild_shard_step_concurrent_graph_mutation_aborts_and_reclaims(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(700)
    hx = dependency_shard_hex(prereq)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    dep_a, dep_b = _find_tasks_in_diff_shards(710, 2)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)
    _put_task(task_store, ptx, dep_b)

    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dec = dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli
    )
    _mark_dep_graph_clean(proj_store, graph_rev=dec.graph_rev.value)

    actor = _actor()
    step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget())
    assert step.status == "in_progress" and step.cursor is not None
    cand_gen = step.cursor.candidate.candidate_gen
    cand_dir = default_leaf_base_dir(layout, scope_key) / "candidates" / cand_gen
    assert cand_dir.exists()
    saved_cursor = DependencyRebuildCursor.from_dict(json.loads(json.dumps(step.cursor.to_dict())))

    # Mutate dependency graph mid-rebuild.
    dep_graph.edit_dependencies(DependencyEditRequest(task_id=dep_b, depends_on_task_ids=(prereq,)), actor=actor_cli)

    aborted = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=saved_cursor)
    assert aborted.status == "stale"
    assert aborted.cursor is None
    assert aborted.reclaimed is True
    assert not cand_dir.exists()
    with storage.read_only_guard("test_no_stale_publish"):
        health = dep_index.check_health_readonly(hx)
    assert health[0].healthy is False


def test_rebuild_shard_step_concurrent_scope_mutation_conflict_and_reclaims(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(800)
    hx = dependency_shard_hex(prereq)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    (dep_a,) = _find_tasks_in_diff_shards(810, 1)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)

    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dec = dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli
    )
    _mark_dep_graph_clean(proj_store, graph_rev=dec.graph_rev.value)

    actor = _actor()
    cursor: DependencyRebuildCursor | None = None
    while True:
        step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor)
        assert step.status == "in_progress" and step.cursor is not None
        cursor = step.cursor
        if cursor.phase == "publish":
            break

    cand_dir = default_leaf_base_dir(layout, scope_key) / "candidates" / cursor.candidate.candidate_gen
    assert cand_dir.exists()

    # Bump only the dep:<shard> ScopeFence (leaving graph_rev unchanged) to trigger ScopeEvidence conflict.
    _bump_scope(proj_store, scope_key, "tx-concurrent-scope-bump", min_source_rev=dec.graph_rev.value)

    conflict = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor)
    assert conflict.status == "conflict"
    assert conflict.cursor is None
    assert conflict.reclaimed is True
    assert not cand_dir.exists()


def test_read_edge_page_step_budget_and_staleness(tmp_path: Path) -> None:
    _layout, _store, proj_store, task_store, ptx, dep_graph, _dep_index = _setup_env(tmp_path)
    prereq = _task_id(900)
    dep_a, dep_b = _find_tasks_in_diff_shards(910, 2)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)
    _put_task(task_store, ptx, dep_b)

    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli)
    dep_graph.edit_dependencies(DependencyEditRequest(task_id=dep_b, depends_on_task_ids=(prereq,)), actor=actor_cli)

    snap = proj_store.reader.read_dependency_graph(ensure_durable=True)
    tight = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=8, operations_limit=1, bytes_limit=64 * 1024, soft_deadline_ms=10_000),
        clock_ns=time.monotonic_ns,
    )
    step1 = dep_graph.read_edge_page_step(snap, budget=tight)
    assert step1.done is False
    assert step1.stale is False
    assert step1.page is not None
    assert step1.next_cursor is not None

    # Exhausted budget leaves continuation cursor intact.
    exhausted = dep_graph.read_edge_page_step(snap, cursor=step1.next_cursor, budget=tight)
    assert exhausted.done is False
    assert exhausted.exhausted_reason is kernel.ExhaustionReason.OPERATIONS
    assert exhausted.next_cursor == step1.next_cursor

    # Mismatched graph_rev snapshot reports stale=True immediately.
    stale_snap = project.DependencyGraphSnapshot(graph_rev=snap.graph_rev + 1, cell_incarnation=snap.cell_incarnation)
    stale_step = dep_graph.read_edge_page_step(stale_snap, cursor=step1.next_cursor)
    assert stale_step.stale is True
    assert stale_step.done is False


def test_rebuild_shard_step_empty_graph_publishes_empty_manifest(tmp_path: Path) -> None:
    _layout, _store, proj_store, _task_store, _ptx, _dep_graph, dep_index = _setup_env(tmp_path)
    _mark_dep_graph_clean(proj_store, graph_rev=0)
    hx = "00"
    actor = _actor()
    cursor: DependencyRebuildCursor | None = None
    for _ in range(10):
        step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor)
        if step.status == "published":
            assert step.result is not None and step.result.view_root is not None
            break
        assert step.status == "in_progress" and step.cursor is not None
        cursor = DependencyRebuildCursor.from_dict(json.loads(json.dumps(step.cursor.to_dict())))
    else:
        raise AssertionError("Empty graph rebuild did not publish")

    with storage.read_only_guard("test_empty_graph_healthy"):
        health = dep_index.check_health_readonly(hx)
    assert health[0].healthy is True
    assert health[0].entry_count == 0
    assert health[0].covered_graph_rev == 0


def test_rebuild_shard_step_high_out_degree_multi_page_overflow(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(1500)
    hx = dependency_shard_hex(prereq)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    dep_ids = tuple(sorted(_task_id(2000 + i) for i in range(280)))
    assert len(dep_ids) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT

    _put_task(task_store, ptx, prereq)
    for dep_id in dep_ids:
        _put_task(task_store, ptx, dep_id)
    actor_cli = _actor(kernel.PrincipalKind.CLI)
    batch_edges = {dep_id: (prereq,) for dep_id in dep_ids}
    snap = dep_graph.register_submission_edges(batch_edges, tx_id=kernel.TxId("tx-ovf-batch"), actor=actor_cli)
    _mark_dep_graph_clean(proj_store, graph_rev=snap.graph_rev)

    actor = _actor()
    cursor: DependencyRebuildCursor | None = None
    seen_phases: list[str] = []
    tested_exhaustion = False
    turns = 0
    while True:
        turns += 1
        assert turns <= 120, f"did not converge; turns={turns}, phases={seen_phases[-10:]}"
        if not tested_exhaustion and cursor is not None and cursor.phase == "emit_pages":
            ex = dep_index.rebuild_shard_step(
                hx, actor=actor, budget=_turn_budget(ops=1, max_bytes=16 * 1024), cursor=cursor
            )
            assert ex.status == "budget_exhausted"
            assert ex.cursor == cursor
            tested_exhaustion = True
        step = dep_index.rebuild_shard_step(
            hx, actor=actor, budget=_turn_budget(ops=24, max_bytes=512 * 1024), cursor=cursor
        )
        if step.status == "published":
            assert step.result is not None
            cand_gen = step.result.view_root.split("/")[1] if step.result.view_root else ""
            break
        assert step.status == "in_progress" and step.cursor is not None
        seen_phases.append(step.cursor.phase)
        cursor = DependencyRebuildCursor.from_dict(json.loads(json.dumps(step.cursor.to_dict())))

    assert tested_exhaustion is True

    # Candidate overflow files must live under top-level pages/, NOT inside candidates/<gen>/pages/.
    top_ovf = sorted(
        (default_leaf_base_dir(layout, scope_key) / "pages").glob(f"dep_overflow.{prereq.value}.{cand_gen}.*.json")
    )
    assert len(top_ovf) >= 2
    cand_ovf = sorted(
        (default_leaf_base_dir(layout, scope_key) / "candidates" / cand_gen / "pages").glob("dep_overflow.*")
    )
    assert cand_ovf == []

    # Candidate-relative overflow chain must read back cleanly through the published reader.
    with storage.read_only_guard("test_step_overflow_read"):
        targets = dep_index.resolve_wakeup_targets(prereq)
        health = dep_index.check_health_readonly(hx)
    assert health[0].healthy is True
    assert not targets.fallback_bump_catalog
    assert targets.dependent_task_ids == dep_ids


def test_rebuild_shard_step_publish_race_graph_mutation_and_incarnation(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(3000)
    hx = dependency_shard_hex(prereq)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    other_a, other_b = _task_id(3001), _task_id(3002)
    dep_a = _task_id(3003)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, other_a)
    _put_task(task_store, ptx, other_b)
    _put_task(task_store, ptx, dep_a)

    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dec = dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli
    )
    _mark_dep_graph_clean(proj_store, graph_rev=dec.graph_rev.value)

    actor = _actor()
    cursor: DependencyRebuildCursor | None = None
    while True:
        step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor)
        assert step.status == "in_progress" and step.cursor is not None
        cursor = step.cursor
        if cursor.phase == "publish":
            break

    # 1. Incarnation-only change (same graph_rev, different cell_incarnation) must abort stale.
    fake_inc_cursor = DependencyRebuildCursor.from_dict({**cursor.to_dict(), "graph_incarnation": "f" * 32})
    inc_step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=fake_inc_cursor)
    assert inc_step.status == "stale"
    assert inc_step.cursor is None

    # Re-run to publish phase cleanly.
    cursor2: DependencyRebuildCursor | None = None
    while True:
        step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor2)
        assert step.status == "in_progress" and step.cursor is not None
        cursor2 = step.cursor
        if cursor2.phase == "publish":
            break
    cand_dir = default_leaf_base_dir(layout, scope_key) / "candidates" / cursor2.candidate.candidate_gen

    # 2. Mutate an unrelated shard (does NOT bump dep:<hx> scope fence) right before publish.
    dep_graph.register_submission_edges({other_a: (other_b,)}, tx_id=kernel.TxId("tx-unrelated"), actor=actor_cli)
    aborted = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor2)
    assert aborted.status == "stale"
    assert aborted.reclaimed is True
    assert not cand_dir.exists()


def test_rebuild_shard_step_malformed_chunks_and_reservation_cleanup(tmp_path: Path) -> None:
    _layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(4000)
    dep_a = _task_id(4001)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)
    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli)
    snap = proj_store.reader.read_dependency_graph(ensure_durable=True)

    # Inject a failing page reader to prove budget reservation is released cleanly on exception.
    budget = _turn_budget(ops=4, max_bytes=128 * 1024)

    class _BoomReader:
        def read_dependency_edge_page(self, *_args: object, **_kwargs: object) -> object:
            raise RuntimeError("boom_io")

    with pytest.raises(RuntimeError, match="boom_io"):
        project.dependency_graph.read_dependency_edge_page_step(_BoomReader(), snap, budget=budget)
    bs = budget.snapshot()
    assert bs.operations_reserved == 0
    assert bs.bytes_reserved == 0
    assert bs.operations_consumed == 0

    # Duplicate chunk in a single-page shard fails closed.
    hx = dependency_shard_hex(prereq)
    _mark_dep_graph_clean(proj_store, graph_rev=snap.graph_rev)

    dup_entry = project.DependencyEdgeEntry(task_id=dep_a, depends_on=(prereq,), chunk_index=0, chunk_count=2)
    dup_page = project.DependencyEdgePage(
        shard=hx, rev=1, tx_id=kernel.TxId("tx-dup"), prev_page=None, items=(dup_entry, dup_entry)
    )

    class _DupPageReader:
        def read_dependency_edge_page(self, *_args: object, **_kwargs: object) -> project.DependencyEdgePage:
            return dup_page

    orig_reader = dep_index._reader
    try:

        class _ProxyReader:
            def __getattr__(self, name: str) -> object:
                return getattr(orig_reader, name)

            def read_dependency_graph(self, *, ensure_durable: bool = False) -> project.DependencyGraphSnapshot:
                s = orig_reader.read_dependency_graph(ensure_durable=ensure_durable)
                patched_shards = {
                    k: project.DependencyEdgeShardRef(ref=v.ref, digest=v.digest, page_count=1, entry_count=2)
                    for k, v in s.edge_shards.items()
                }
                return project.DependencyGraphSnapshot(
                    graph_rev=s.graph_rev,
                    cell_incarnation=s.cell_incarnation,
                    latest_tx_ref=s.latest_tx_ref,
                    unmaterialized_tx_refs=s.unmaterialized_tx_refs,
                    edge_shards=patched_shards,
                    updated_at=s.updated_at,
                )

            def read_dependency_edge_page(self, *_args: object, **_kwargs: object) -> project.DependencyEdgePage:
                return dup_page

        dep_index._reader = _ProxyReader()  # type: ignore[assignment]
        with pytest.raises(
            ProjectionUnavailableError, match="Incomplete/out-of-order chunk|Duplicate or missing chunk"
        ):
            dep_index.rebuild_shard_step(hx, actor=_actor(), budget=_turn_budget())
    finally:
        dep_index._reader = orig_reader


def test_rebuild_shard_step_stale_replay_preserves_live_generation(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(4500)
    hx = dependency_shard_hex(prereq)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    dep_a = _task_id(4501)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)
    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dec = dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli
    )
    _mark_dep_graph_clean(proj_store, graph_rev=dec.graph_rev.value)

    actor = _actor()
    cursor: DependencyRebuildCursor | None = None
    saved_mid: DependencyRebuildCursor | None = None
    while True:
        step = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=cursor)
        if step.status == "published":
            assert step.result is not None and step.result.view_root is not None
            live_manifest = default_leaf_base_dir(layout, scope_key) / step.result.view_root
            break
        assert step.status == "in_progress" and step.cursor is not None
        if saved_mid is None and step.cursor.phase == "publish":
            saved_mid = DependencyRebuildCursor.from_dict(json.loads(json.dumps(step.cursor.to_dict())))
        cursor = step.cursor

    assert saved_mid is not None and live_manifest.exists()
    # Replaying the already-published cursor must conflict (scope rev moved) and refuse to delete live manifest.
    replayed = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=saved_mid)
    assert replayed.status == "conflict"
    assert live_manifest.exists()
    with storage.read_only_guard("test_live_still_healthy"):
        health = dep_index.check_health_readonly(hx)
    assert health[0].healthy is True


def test_rebuild_shard_step_mixed_prereq_spill_boundary_and_overflow_survives_replay(tmp_path: Path) -> None:
    layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    # Find two prerequisites in the same shard_hex with deterministic ordering prereq_a < prereq_b.
    prereq_a = _task_id(5000)
    hx = dependency_shard_hex(prereq_a)
    scope_key = kernel.ScopeKey(f"dep:{hx}")
    seed = 5001
    while True:
        cand = _task_id(seed)
        seed += 1
        if dependency_shard_hex(cand) == hx:
            prereq_b = cand
            break
    if prereq_b.value < prereq_a.value:
        prereq_a, prereq_b = prereq_b, prereq_a

    # Exact 256 deps on prereq_a (_SPILL_PAGE_MAX_ITEMS) + 2 deps on prereq_b:
    # spill page 0 ends with prereq_a and spill page 1 starts with prereq_b!
    deps_a = tuple(sorted(_task_id(6000 + i) for i in range(256)))
    deps_b = tuple(sorted(_task_id(6500 + i) for i in range(2)))
    for tid in (prereq_a, prereq_b, *deps_a, *deps_b):
        _put_task(task_store, ptx, tid)

    actor_cli = _actor(kernel.PrincipalKind.CLI)
    batch: dict[kernel.TaskId, tuple[kernel.TaskId, ...]] = {d: (prereq_a,) for d in deps_a}
    for d in deps_b:
        batch[d] = (prereq_b,)
    snap = dep_graph.register_submission_edges(batch, tx_id=kernel.TxId("tx-mixed-boundary"), actor=actor_cli)
    _mark_dep_graph_clean(proj_store, graph_rev=snap.graph_rev)

    actor = _actor()
    cursor: DependencyRebuildCursor | None = None
    saved_publish_cursor: DependencyRebuildCursor | None = None
    for _ in range(150):
        step = dep_index.rebuild_shard_step(
            hx, actor=actor, budget=_turn_budget(ops=24, max_bytes=512 * 1024), cursor=cursor
        )
        if step.status == "published":
            assert step.result is not None
            break
        assert step.cursor is not None
        if saved_publish_cursor is None and step.cursor.phase == "publish":
            saved_publish_cursor = DependencyRebuildCursor.from_dict(json.loads(json.dumps(step.cursor.to_dict())))
        cursor = DependencyRebuildCursor.from_dict(json.loads(json.dumps(step.cursor.to_dict())))
    else:
        raise AssertionError("Mixed-prereq rebuild did not publish")

    assert saved_publish_cursor is not None
    # Verify actual spill-page boundary: page 0 ends with prereq_a, page 1 starts with prereq_b.
    spill_dir = (
        default_leaf_base_dir(layout, scope_key) / "candidates" / saved_publish_cursor.candidate.candidate_gen / "spill"
    )
    run_idx = saved_publish_cursor.merge_head
    p0_doc = json.loads((spill_dir / f"r{run_idx:06d}_p000000.json").read_text(encoding="utf-8"))
    p1_doc = json.loads((spill_dir / f"r{run_idx:06d}_p000001.json").read_text(encoding="utf-8"))
    assert p0_doc["entries"][-1]["p"] == prereq_a.value
    assert p1_doc["entries"][0]["p"] == prereq_b.value

    with storage.read_only_guard("test_mixed_prereq_wakeup"):
        ta = dep_index.resolve_wakeup_targets(prereq_a)
        tb = dep_index.resolve_wakeup_targets(prereq_b)
    assert not ta.fallback_bump_catalog and ta.dependent_task_ids == deps_a
    assert not tb.fallback_bump_catalog and tb.dependent_task_ids == deps_b

    # Replaying the stale publish cursor must conflict AND preserve all live entries.
    replayed = dep_index.rebuild_shard_step(hx, actor=actor, budget=_turn_budget(), cursor=saved_publish_cursor)
    assert replayed.status == "conflict"
    with storage.read_only_guard("test_mixed_prereq_after_replay"):
        ta_after = dep_index.resolve_wakeup_targets(prereq_a)
        tb_after = dep_index.resolve_wakeup_targets(prereq_b)
    assert ta_after.dependent_task_ids == deps_a
    assert tb_after.dependent_task_ids == deps_b


def test_rebuild_shard_step_rejected_commit_releases_reservation(tmp_path: Path) -> None:
    _layout, _store, proj_store, task_store, ptx, dep_graph, _dep_index = _setup_env(tmp_path)
    prereq = _task_id(7000)
    dep_a = _task_id(7001)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)
    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli)
    snap = proj_store.reader.read_dependency_graph(ensure_durable=True)

    inner = _turn_budget(ops=4, max_bytes=128 * 1024)

    class _RejectCommitBudget:
        def __getattr__(self, name: str) -> object:
            return getattr(inner, name)

        def commit(self, *_args: object, **_kwargs: object) -> None:
            raise RuntimeError("commit_rejected")

    with pytest.raises(RuntimeError, match="commit_rejected"):
        project.dependency_graph.read_dependency_edge_page_step(
            proj_store.reader,
            snap,
            budget=_RejectCommitBudget(),  # type: ignore[arg-type]
        )
    bs = inner.snapshot()
    assert bs.operations_reserved == 0
    assert bs.bytes_reserved == 0


def test_rebuild_shard_step_cross_page_malformed_chunks_rejected(tmp_path: Path) -> None:
    _layout, _store, proj_store, task_store, ptx, dep_graph, dep_index = _setup_env(tmp_path)
    prereq = _task_id(7100)
    dep_a = _task_id(7101)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, dep_a)
    hx = dependency_shard_hex(prereq)
    actor_cli = _actor(kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(DependencyEditRequest(task_id=dep_a, depends_on_task_ids=(prereq,)), actor=actor_cli)
    _mark_dep_graph_clean(proj_store, graph_rev=proj_store.reader.read_dependency_graph(ensure_durable=True).graph_rev)

    # Craft a 2-page chain where chunk (1/2) on head page is followed by chunk (1/2) on prev page (duplicate cross-page).
    c1 = project.DependencyEdgeEntry(task_id=dep_a, depends_on=(prereq,), chunk_index=1, chunk_count=2)
    prev_ref = project.DependencyEdgeShardRef(
        ref="pages/s00.r0000000001.dup.p0000.00000000.json",
        digest=_digest("prev"),
        page_count=1,
        entry_count=1,
    )
    head_page = project.DependencyEdgePage(
        shard=hx, rev=1, tx_id=kernel.TxId("tx-cp1"), prev_page=prev_ref, items=(c1,)
    )
    prev_page = project.DependencyEdgePage(shard=hx, rev=1, tx_id=kernel.TxId("tx-cp0"), prev_page=None, items=(c1,))

    orig_reader = dep_index._reader
    try:

        class _CrossPageReader:
            def __getattr__(self, name: str) -> object:
                return getattr(orig_reader, name)

            def read_dependency_graph(self, *, ensure_durable: bool = False) -> project.DependencyGraphSnapshot:
                s = orig_reader.read_dependency_graph(ensure_durable=ensure_durable)
                patched = {
                    k: project.DependencyEdgeShardRef(ref=v.ref, digest=v.digest, page_count=2, entry_count=2)
                    for k, v in s.edge_shards.items()
                }
                return project.DependencyGraphSnapshot(
                    graph_rev=s.graph_rev,
                    cell_incarnation=s.cell_incarnation,
                    latest_tx_ref=s.latest_tx_ref,
                    unmaterialized_tx_refs=s.unmaterialized_tx_refs,
                    edge_shards=patched,
                    updated_at=s.updated_at,
                )

            def read_dependency_edge_page(
                self, page_ref: str, *, expected_digest: object = None, ensure_durable: bool = False
            ) -> project.DependencyEdgePage:
                return prev_page if page_ref == prev_ref.ref else head_page

        dep_index._reader = _CrossPageReader()  # type: ignore[assignment]
        step1 = dep_index.rebuild_shard_step(hx, actor=_actor(), budget=_turn_budget())
        assert step1.status == "in_progress" and step1.cursor is not None
        with pytest.raises(ProjectionUnavailableError, match="Duplicate or missing chunk"):
            dep_index.rebuild_shard_step(hx, actor=_actor(), budget=_turn_budget(), cursor=step1.cursor)
    finally:
        dep_index._reader = orig_reader
