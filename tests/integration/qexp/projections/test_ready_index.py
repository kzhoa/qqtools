"""Integration tests for ``qexp_v2.projections.ready`` (G2-PR05)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import (
    COW_INLINE_PAGE_DIR_LIMIT,
    COW_MANIFEST_MAX_BYTES,
    CoverageState,
    CowPageStore,
    MonotonicDelta,
    ProjectionUnavailableError,
)
from qqtools.plugins.qexp.projections.ready import (
    MAX_SUBSETS_PER_OWNER,
    READY_PAGE_MAX_BYTES,
    READY_PAGE_MAX_ENTRIES,
    READY_STALE_PREFIX_COMPACT_THRESHOLD,
    BucketEntry,
    BucketMeta,
    PersistedBucketAddress,
    ReadyIndex,
    bucket_name_for_address,
    compute_task_relative_position,
    eligibility_key_for_machines,
    owner_key_from_scope_key,
    ready_owner_dir,
)

_UTC = datetime(2026, 12, 21, 18, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T18:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-ready-idx")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_MACHINE_C = kernel.MachineName("gpu-03")
_GROUP = kernel.GroupName("train-grp")
_RUNTIME_ID = kernel.RuntimeId("b" * 64)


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
    ReadyIndex,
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
    ready_index = ReadyIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        project_store=proj_store,
    )
    return layout, store, proj_store, task_store, ptx, ready_index


def _init_scope_fence(
    proj_store: project.ProjectStore,
    scope_key: kernel.ScopeKey,
    *,
    tx_id: str = "tx-init-1",
    ensure_catalog: bool = True,
) -> project.ScopeFenceSnapshot:
    actor = _actor()
    locks = proj_store.locks
    with locks.shared(locks.schema_key()):
        if ensure_catalog:
            cat_scope = kernel.ScopeKey("ready:catalog")
            with locks.exclusive(locks.scope_key(cat_scope)):
                if proj_store.reader.read_scope_fence(cat_scope, ensure_durable=True) is None:
                    proj_store.commit_scope_rebuild(
                        project.CommitScopeRebuildRequest(
                            scope_key=cat_scope,
                            expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                            tx_id=kernel.TxId(f"cat-{tx_id}"),
                            covered_rev=1,
                            scope_incarnation=kernel.Incarnation("cat-inc-1"),
                            updated_at=_UTC,
                        ),
                        actor=actor,
                    )
        with locks.exclusive(locks.scope_key(scope_key)):
            return proj_store.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=scope_key,
                    expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                    tx_id=kernel.TxId(tx_id),
                    covered_rev=1,
                    scope_incarnation=kernel.Incarnation(f"inc-{tx_id}"),
                    updated_at=_UTC,
                ),
                actor=actor,
            )


def _register_pending(
    proj_store: project.ProjectStore,
    scope_key: kernel.ScopeKey,
    tx_id: kernel.TxId,
    subject_id: str = "000000000001",
    *,
    min_source_rev: int = 1,
    op_kind: str = "upsert",
    permanent_delete: bool = False,
) -> project.ScopeFenceSnapshot:
    touch = project.ScopeTouch(
        scope_key=scope_key,
        entity_kind="task",
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=subject_id,
        min_source_rev=min_source_rev,
        op_kind=op_kind,
        permanent_delete=permanent_delete,
    )
    return proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(touches=(touch,), tx_id=tx_id, updated_at=_UTC),
        actor=_actor(),
    )[0]


def _upsert_delta(
    tx_id: kernel.TxId,
    task_id: kernel.TaskId,
    *,
    queue_rank: int,
    source_task_rev: int,
    ready_generation: int = 1,
    eligibility_key: str = "any",
    lane: str = "gpu",
    width: int = 1,
    machines: tuple[str, ...] | None = None,
) -> MonotonicDelta:
    payload: dict[str, object] = {
        "queue_rank": queue_rank,
        "task_id": task_id.value,
        "ready_generation": ready_generation,
        "source_task_rev": source_task_rev,
        "tombstone_bit": 0,
        "eligibility_key": eligibility_key,
        "lane": lane,
        "width": width,
    }
    if machines is not None:
        payload["machines"] = list(machines)
    return MonotonicDelta(
        tx_id=tx_id,
        entity_id=task_id.value,
        source_rev=(source_task_rev, 0),
        op="upsert",
        tombstone_bit=0,
        payload=payload,
    )


def _delete_delta(tx_id: kernel.TxId, task_id: kernel.TaskId, *, source_task_rev: int, permanent: bool = False):
    bit = 1 if permanent else 0
    return MonotonicDelta(
        tx_id=tx_id,
        entity_id=task_id.value,
        source_rev=(source_task_rev, bit),
        op="delete",
        tombstone_bit=bit,  # type: ignore[arg-type]
    )


def _put_task(
    task_store: TaskCellStore,
    ptx: ProjectTx,
    task_id: kernel.TaskId,
    *,
    group_name: kernel.GroupName | None = _GROUP,
    machines: tuple[kernel.MachineName, ...] | None = None,
    phase: str = "queued",
    paused: bool = False,
    queue_rank: int = 10,
    lane: kernel.Lane = kernel.Lane.GPU,
    gpus: int = 1,
    cpus: int | None = None,
) -> TaskAggregate:
    if group_name is not None:
        placement = kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
    else:
        assert machines is not None
        placement = kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=tuple(sorted(machines)))
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=group_name,
        phase=phase,  # type: ignore[arg-type]
        placement=placement,
        spec_ref=TaskSpecRef(
            lane=lane,
            requested_gpus=gpus,
            requested_cpus=cpus,
            working_directory="/tmp/work",
            spec_digest=_digest(task_id.value),
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE_A),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=queue_rank,
            paused=paused,
            paused_at=_UTC_STR if paused else None,
        ),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"put-{task_id.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res.task is not None
    return res.task


def test_eligibility_delegates_to_kernel_and_enforces_subset_limit(tmp_path: Path) -> None:
    assert eligibility_key_for_machines(None) == ("any", None, ())
    assert eligibility_key_for_machines([]) == ("any", None, ())
    assert eligibility_key_for_machines([_MACHINE_A]) == ("m.gpu-01", None, ("gpu-01",))

    expected_sub = kernel.machine_subset_id([_MACHINE_A, _MACHINE_B, _MACHINE_C])
    key, sub_id, ordered = eligibility_key_for_machines([_MACHINE_C, _MACHINE_A, _MACHINE_B, _MACHINE_A])
    assert sub_id == expected_sub
    assert key == f"sub.{expected_sub}"
    assert ordered == ("gpu-01", "gpu-02", "gpu-03")

    addr = PersistedBucketAddress(owner_key="standalone", eligibility_key=key, lane="gpu", width=2)
    assert addr.bucket_name == bucket_name_for_address(addr) == f"sub.{expected_sub}.gpu.w2"
    assert PersistedBucketAddress.from_dict(addr.to_dict()) == addr
    assert owner_key_from_scope_key(kernel.ScopeKey("ready:standalone")) == "standalone"

    layout, _store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    assert ready_owner_dir(layout, "standalone") == layout.ready_indexes_dir / "owners" / "standalone"
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-sub-init")

    tx_id = kernel.TxId("tx-sub-64")
    _register_pending(proj_store, scope, tx_id)
    deltas_64 = []
    for idx in range(MAX_SUBSETS_PER_OWNER):
        m_pair = (f"n{idx:02d}-a", f"n{idx:02d}-b")
        ekey, _sid, norm = eligibility_key_for_machines(m_pair)
        deltas_64.append(
            _upsert_delta(
                tx_id, _task_id(idx + 1), queue_rank=idx, source_task_rev=1, eligibility_key=ekey, machines=norm
            )
        )
    assert ready_index.apply_ready_deltas(scope, tx_id, deltas_64, actor=_actor()) == "published"
    manifest = ready_index.read_owner_manifest(scope)
    assert manifest is not None
    assert len(manifest.subsets) == MAX_SUBSETS_PER_OWNER

    # 65th distinct subset must be rejected.
    tx_65 = kernel.TxId("tx-sub-65")
    _register_pending(proj_store, scope, tx_65)
    ekey_65, _sid_65, norm_65 = eligibility_key_for_machines(("extra-a", "extra-b"))
    with pytest.raises(ProjectionUnavailableError, match="MAX_SUBSETS_PER_OWNER"):
        ready_index.apply_ready_deltas(
            scope,
            tx_65,
            [
                _upsert_delta(
                    tx_65, _task_id(999), queue_rank=999, source_task_rev=1, eligibility_key=ekey_65, machines=norm_65
                )
            ],
            actor=_actor(),
        )


def test_bucket_ordering_multipage_monotonicity_and_floor_clear(tmp_path: Path) -> None:
    layout, _store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-ord-init")

    # Insert 600 tasks in scrambled rank order -> must split across >= 2 pages strictly sorted.
    tx_bulk = kernel.TxId("tx-bulk-600")
    _register_pending(proj_store, scope, tx_bulk)
    bulk_deltas = [
        _upsert_delta(tx_bulk, _task_id(i + 1), queue_rank=(600 - i) // 3, source_task_rev=2) for i in range(600)
    ]
    assert ready_index.apply_ready_deltas(scope, tx_bulk, bulk_deltas, actor=_actor()) == "published"

    manifest = ready_index.read_owner_manifest(scope)
    assert manifest is not None
    bname = "any.gpu.w1"
    meta = manifest.buckets[bname]
    assert meta.entry_count == 600
    assert len(meta.page_refs) >= 2
    assert all(ref.entry_count <= READY_PAGE_MAX_ENTRIES for ref in meta.page_refs)
    for ref in meta.page_refs:
        assert (ready_owner_dir(layout, "group.train-grp") / ref.page_path).stat().st_size <= READY_PAGE_MAX_BYTES

    entries = list(ready_index.iter_bucket_entries(scope, bname, manifest=manifest))
    assert [e.sort_key for e in entries] == sorted(e.sort_key for e in entries)
    assert len(entries) == 600
    assert BucketMeta.from_dict(meta.to_dict()) == meta

    # Verify out-of-order suppression, permanent delete (rev, 1), and full floor clearing on pending_empty.
    t_target = _task_id(10)
    tx_stale = kernel.TxId("tx-stale-v1")
    _register_pending(proj_store, scope, tx_stale, subject_id=t_target.value)
    assert (
        ready_index.apply_ready_deltas(
            scope,
            tx_stale,
            [_upsert_delta(tx_stale, t_target, queue_rank=1, source_task_rev=1)],
            actor=_actor(),
        )
        == "noop_monotonic"
    )

    # Register two concurrent pending tx so permanent delete leaves pending non-empty first.
    tx_del = kernel.TxId("tx-perm-del")
    tx_hold = kernel.TxId("tx-hold-open")
    _register_pending(proj_store, scope, tx_del, subject_id=t_target.value, permanent_delete=True)
    _register_pending(proj_store, scope, tx_hold, subject_id=t_target.value)
    assert (
        ready_index.apply_ready_deltas(
            scope,
            tx_del,
            [_delete_delta(tx_del, t_target, source_task_rev=6, permanent=True)],
            actor=_actor(),
        )
        == "published"
    )
    mid_manifest = ready_index.read_owner_manifest(scope)
    assert mid_manifest is not None
    assert t_target.value in mid_manifest.deletion_floors
    assert mid_manifest.deletion_floors[t_target.value].rev == (6,)
    assert mid_manifest.deletion_floors[t_target.value].tombstone_bit == 1

    # Equal-rev non-tombstone upsert (6, 0) must be suppressed by floor (6, 1).
    tx_resurrect = kernel.TxId("tx-resurrect-6")
    _register_pending(proj_store, scope, tx_resurrect, subject_id=t_target.value)
    assert (
        ready_index.apply_ready_deltas(
            scope,
            tx_resurrect,
            [_upsert_delta(tx_resurrect, t_target, queue_rank=0, source_task_rev=6)],
            actor=_actor(),
        )
        == "noop_monotonic"
    )

    # Clearing the last pending tx (tx_hold) must clear ALL deletion_floors including tombstone_bit=1.
    assert ready_index.apply_ready_deltas(scope, tx_hold, [], actor=_actor()) == "published"
    final_manifest = ready_index.read_owner_manifest(scope)
    assert final_manifest is not None
    assert final_manifest.deletion_floors == {}
    assert all(e.task_id != t_target for e in ready_index.iter_bucket_entries(scope, bname, manifest=final_manifest))


def test_compact_stale_prefix_threshold_and_live_preservation(tmp_path: Path) -> None:
    layout, _store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-cmp-init")

    tx_seed = kernel.TxId("tx-cmp-seed")
    _register_pending(proj_store, scope, tx_seed)
    all_ids = [_task_id(i + 1) for i in range(25)]
    deltas = [_upsert_delta(tx_seed, tid, queue_rank=i, source_task_rev=1) for i, tid in enumerate(all_ids)]
    assert ready_index.apply_ready_deltas(scope, tx_seed, deltas, actor=_actor()) == "published"

    bname = "any.gpu.w1"
    before = ready_index.read_owner_manifest(scope)
    assert before is not None
    prev_brev = before.buckets[bname].revision
    seeded_entries = list(ready_index.iter_bucket_entries(scope, bname, manifest=before))

    # Unbound dead_task_ids without expected_bucket_rev must fail closed.
    below = READY_STALE_PREFIX_COMPACT_THRESHOLD - 1
    with pytest.raises(kernel.ValidationError, match="expected_bucket_rev"):
        ready_index.compact_stale_prefix(scope, bname, dead_task_ids=all_ids[:below], actor=_actor())

    # Below threshold returns False.
    assert ready_index.compact_stale_prefix(scope, bname, dead_entries=seeded_entries[:below], actor=_actor()) is False

    # Stale bucket revision returns False.
    assert (
        ready_index.compact_stale_prefix(
            scope,
            bname,
            dead_task_ids=all_ids[:READY_STALE_PREFIX_COMPACT_THRESHOLD],
            expected_bucket_rev=prev_brev + 99,
            actor=_actor(),
        )
        is False
    )

    # P1 #5: task re-enqueued with newer (source_task_rev, ready_generation) MUST be preserved during compaction.
    reborn_id = all_ids[READY_STALE_PREFIX_COMPACT_THRESHOLD]
    tx_reborn = kernel.TxId("tx-cmp-reborn")
    _register_pending(proj_store, scope, tx_reborn, subject_id=reborn_id.value)
    assert (
        ready_index.apply_ready_deltas(
            scope,
            tx_reborn,
            [
                _upsert_delta(
                    tx_reborn,
                    reborn_id,
                    queue_rank=READY_STALE_PREFIX_COMPACT_THRESHOLD,
                    source_task_rev=2,
                    ready_generation=2,
                )
            ],
            actor=_actor(),
        )
        == "published"
    )

    # First 16 are truly dead (matches old version); entry 16 is stale-observed (1, 1) but actually live (2, 2).
    dead_obs = seeded_entries[: READY_STALE_PREFIX_COMPACT_THRESHOLD + 1]
    assert ready_index.compact_stale_prefix(scope, bname, dead_entries=dead_obs, actor=_actor()) is True
    after = ready_index.read_owner_manifest(scope)
    assert after is not None
    assert after.buckets[bname].revision > prev_brev
    assert after.buckets[bname].dead_prefix_count == 0
    remaining = list(ready_index.iter_bucket_entries(scope, bname, manifest=after))
    assert [e.task_id for e in remaining] == all_ids[READY_STALE_PREFIX_COMPACT_THRESHOLD:]
    assert remaining[0].source_task_rev == 2 and remaining[0].ready_generation == 2


def test_compute_task_relative_position_binary_search_and_budget(tmp_path: Path) -> None:
    layout, _store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-pos-init")

    count = READY_PAGE_MAX_ENTRIES * 2 + 50  # 3 pages
    tx_seed = kernel.TxId("tx-pos-seed")
    _register_pending(proj_store, scope, tx_seed)
    ids = [_task_id(i + 1) for i in range(count)]
    deltas = [_upsert_delta(tx_seed, tid, queue_rank=i * 2, source_task_rev=1) for i, tid in enumerate(ids)]
    assert ready_index.apply_ready_deltas(scope, tx_seed, deltas, actor=_actor()) == "published"

    bname = "any.gpu.w1"
    target_idx = READY_PAGE_MAX_ENTRIES + 123
    target_id = ids[target_idx]
    target_rank = target_idx * 2

    # Helper binary search over in-memory sequence.
    entries = list(ready_index.iter_bucket_entries(scope, bname))
    assert compute_task_relative_position(target_rank, target_id, entries) == target_idx
    assert compute_task_relative_position(target_rank - 1, target_id, entries) == target_idx
    assert compute_task_relative_position(0, target_id, []) is None

    # Exact page binary search across 3 pages reads only 1 page when rank is known.
    assert (
        ready_index.compute_task_relative_position(scope, bname, target_id, target_rank=target_rank, max_page_reads=1)
        == target_idx
    )
    assert ready_index.compute_task_relative_position(
        scope, bname, target_id, target_rank=target_rank, max_page_reads=0
    ) == (f">{READY_PAGE_MAX_ENTRIES}")
    # Without rank hint (and no TaskAggregate on disk), sequential scan respects max_page_reads=1.
    budget_hit = ready_index.compute_task_relative_position(scope, bname, target_id, max_page_reads=1)
    assert isinstance(budget_hit, str) and budget_hit == f">{READY_PAGE_MAX_ENTRIES}"
    assert ready_index.compute_task_relative_position(scope, bname, _task_id(99999), max_page_reads=10) is None


def test_rebuild_owner_deterministic_and_readonly_guard(tmp_path: Path) -> None:
    layout, store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-rb-init")

    t_q1 = _put_task(task_store, ptx, _task_id(1), queue_rank=20)
    t_q2 = _put_task(task_store, ptx, _task_id(2), queue_rank=5)
    _put_task(task_store, ptx, _task_id(3), queue_rank=1, paused=True)
    _put_task(task_store, ptx, _task_id(4), queue_rank=2, phase="running")
    _put_task(task_store, ptx, _task_id(5), queue_rank=3, phase="succeeded")
    _put_task(task_store, ptx, _task_id(6), queue_rank=4, group_name=None, machines=(_MACHINE_A,))

    # P2 #13: consecutive rebuilds allocate fresh distinct incarnations, while identical starting state is deterministic.
    res1 = ready_index.rebuild_owner(scope, actor=_actor(), updated_at=_UTC)
    res2 = ready_index.rebuild_owner(scope, actor=_actor(), updated_at=_UTC)
    assert res1.scope_incarnation != res2.scope_incarnation
    assert res2.snapshot.rev.value > res1.snapshot.rev.value

    # Identical starting state in a second project produces identical deterministic incarnation.
    _l2, _s2, ps2, ts2, ptx2, ri2 = _setup_env(tmp_path / "twin")
    _init_scope_fence(ps2, scope, tx_id="tx-rb-init")
    _put_task(ts2, ptx2, _task_id(1), queue_rank=20)
    _put_task(ts2, ptx2, _task_id(2), queue_rank=5)
    _put_task(ts2, ptx2, _task_id(3), queue_rank=1, paused=True)
    _put_task(ts2, ptx2, _task_id(4), queue_rank=2, phase="running")
    _put_task(ts2, ptx2, _task_id(5), queue_rank=3, phase="succeeded")
    _put_task(ts2, ptx2, _task_id(6), queue_rank=4, group_name=None, machines=(_MACHINE_A,))
    twin_res1 = ri2.rebuild_owner(scope, actor=_actor(), updated_at=_UTC)
    assert twin_res1.scope_incarnation == res1.scope_incarnation

    # Mark ready:catalog dirty with a pending write -> health MUST fail closed (AB-03).
    cat_scope = kernel.ScopeKey("ready:catalog")
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=cat_scope,
                    entity_kind="catalog",
                    subject_id=cat_scope.value,
                    min_source_rev=1,
                    op_kind="catalog_update",
                ),
            ),
            tx_id=kernel.TxId("cat-dirty-before-clean"),
            updated_at=_UTC,
        ),
        actor=_actor(),
    )
    with storage.read_only_guard():
        dirty_health = ready_index.check_health_readonly(scope)
        assert dirty_health.healthy is False
        assert kernel.ScopeKey("ready:catalog") in dirty_health.coverage.dirty_scope_ids

    # Clean ready:catalog fence (as publisher/reconciler would in production).
    cat = proj_store.reader.read_scope_fence(cat_scope, ensure_durable=True)
    assert cat is not None
    with proj_store.locks.shared(proj_store.locks.schema_key(), create=False):
        with proj_store.locks.exclusive(proj_store.locks.scope_key(cat_scope)):
            proj_store.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=cat_scope,
                    expected_rev=kernel.ExpectedRevision(cat.rev),
                    tx_id=kernel.TxId("cat-clean-after-put"),
                    covered_rev=cat.rev.value + 1,
                    scope_incarnation=cat.scope_incarnation,
                    clear_tx_ids=tuple(it.tx_id for it in cat.pending.values()),
                    updated_at=_UTC,
                ),
                actor=_actor(),
            )

    with storage.read_only_guard():
        manifest = ready_index.read_owner_manifest(scope)
        assert manifest is not None
        assert list(manifest.buckets) == ["any.gpu.w1"]
        entries = list(ready_index.iter_bucket_entries(scope, "any.gpu.w1", manifest=manifest))
        assert [e.task_id for e in entries] == [t_q2.task_id, t_q1.task_id]
        health = ready_index.check_health_readonly(scope)
        assert health.healthy is True
        assert health.bucket_count == 1
        assert health.entry_count == 2
        assert health.coverage.state is CoverageState.VERIFIED
        assert health.coverage.verdict is kernel.ProofVerdict.VERIFIED

        # Uninitialized owner scope also remains zero-write under read_only_guard().
        missing_health = ready_index.check_health_readonly(kernel.ScopeKey("ready:machine.gpu-99"))
        assert missing_health.healthy is False
        assert missing_health.coverage.state is CoverageState.UNVERIFIED


def test_bucket_empty_and_recreate_no_page_collision(tmp_path: Path) -> None:
    """P1 #4: enqueue -> empty bucket -> re-enqueue same bucket advances revision with zero collision."""
    _layout, _store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-rec-init")
    bname = "any.gpu.w1"
    t1, t2 = _task_id(101), _task_id(102)

    tx1 = kernel.TxId("tx-rec-enq-1")
    _register_pending(proj_store, scope, tx1, subject_id=t1.value)
    assert (
        ready_index.apply_ready_deltas(
            scope, tx1, [_upsert_delta(tx1, t1, queue_rank=1, source_task_rev=1)], actor=_actor()
        )
        == "published"
    )
    m1 = ready_index.read_owner_manifest(scope)
    assert m1 is not None and bname in m1.buckets
    rev1 = m1.buckets[bname].revision

    tx2 = kernel.TxId("tx-rec-del-1")
    _register_pending(proj_store, scope, tx2, subject_id=t1.value)
    assert (
        ready_index.apply_ready_deltas(scope, tx2, [_delete_delta(tx2, t1, source_task_rev=2)], actor=_actor())
        == "published"
    )
    m2 = ready_index.read_owner_manifest(scope)
    assert m2 is not None and bname not in m2.buckets

    tx3 = kernel.TxId("tx-rec-enq-2")
    _register_pending(proj_store, scope, tx3, subject_id=t2.value)
    assert (
        ready_index.apply_ready_deltas(
            scope, tx3, [_upsert_delta(tx3, t2, queue_rank=2, source_task_rev=1)], actor=_actor()
        )
        == "published"
    )
    m3 = ready_index.read_owner_manifest(scope)
    assert m3 is not None and bname in m3.buckets
    assert m3.buckets[bname].revision > rev1
    assert [e.task_id for e in ready_index.iter_bucket_entries(scope, bname, manifest=m3)] == [t2]


def test_two_level_manifest_dir_promotion_over_128_pages(tmp_path: Path) -> None:
    """P1 #8: >128 bucket pages route through CowPageStore two-level dir nodes within 64 KiB manifest cap."""
    layout, store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-2l-init")

    # 135 distinct widths -> 135 buckets (1 page each), exceeding COW_INLINE_PAGE_DIR_LIMIT (128).
    page_count = COW_INLINE_PAGE_DIR_LIMIT + 7
    tx_id = kernel.TxId("tx-2l-135")
    _register_pending(proj_store, scope, tx_id)
    deltas = [
        _upsert_delta(tx_id, _task_id(i + 1), queue_rank=i, source_task_rev=1, width=i + 1) for i in range(page_count)
    ]
    assert ready_index.apply_ready_deltas(scope, tx_id, deltas, actor=_actor()) == "published"

    fence = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None and fence.view_root is not None
    owner_dir = ready_owner_dir(layout, "group.train-grp")
    assert (owner_dir / fence.view_root).stat().st_size <= COW_MANIFEST_MAX_BYTES

    cow = CowPageStore(owner_dir, project_id=_PROJECT_ID, domain="ready", scope_key=scope, storage=store)
    raw = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
    assert raw["page_index_mode"] == "two_level"
    assert raw["page_refs"] == []
    assert len(raw["page_dir_refs"]) >= 2
    assert all("page_refs" not in desc for desc in raw["buckets"].values())
    assert any((owner_dir / d["dir_path"]).is_file() for d in raw["page_dir_refs"])

    with storage.read_only_guard():
        manifest = ready_index.read_owner_manifest(scope)
        assert manifest is not None
        assert len(manifest.buckets) == page_count
        for i in range(page_count):
            bname = f"any.gpu.w{i + 1}"
            entries = list(ready_index.iter_bucket_entries(scope, bname, manifest=manifest))
            assert [e.task_id for e in entries] == [_task_id(i + 1)]


def test_interrupted_page_write_replay_and_concurrent_compact_fence_advance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1 #2: content-addressed bucket pages allow idempotent & modified retries; compaction rejects stale fence."""
    from qqtools.plugins.qexp.projections.ready import layout as rl

    layout, store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-int-init")
    owner_dir = ready_owner_dir(layout, "group.train-grp")
    cow = CowPageStore(owner_dir, project_id=_PROJECT_ID, domain="ready", scope_key=scope, storage=store)

    # Register tx1 FIRST so the orphan page is written at the exact same proposed m_rev as apply_ready_deltas.
    t1, t2 = _task_id(201), _task_id(202)
    addr = PersistedBucketAddress("group.train-grp", "any", "gpu", 1)
    tx1 = kernel.TxId("tx-int-retry-same")
    _register_pending(proj_store, scope, tx1, subject_id=t1.value)
    fence0 = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    m0 = ready_index.read_owner_manifest(scope)
    assert fence0 is not None
    proposed_rev1 = max((0 if m0 is None else m0.rev) + 1, fence0.rev.value + 1)
    orphan1 = rl.write_bucket_pages(
        cow, fence0.scope_incarnation.value, addr, proposed_rev1, [BucketEntry(1, t1, 1, 1, 0)]
    )
    orphan1_path = owner_dir / orphan1.page_refs[0].page_path
    assert orphan1_path.is_file()

    # Identical retry at the exact same m_rev MUST reuse byte-identical page without AlreadyExistsError.
    assert (
        ready_index.apply_ready_deltas(
            scope, tx1, [_upsert_delta(tx1, t1, queue_rank=1, source_task_rev=1)], actor=_actor()
        )
        == "published"
    )
    m1 = ready_index.read_owner_manifest(scope)
    assert m1 is not None and m1.rev == proposed_rev1
    assert m1.buckets["any.gpu.w1"].revision == proposed_rev1
    assert owner_dir / m1.buckets["any.gpu.w1"].page_refs[0].page_path == orphan1_path
    assert [e.task_id for e in ready_index.iter_bucket_entries(scope, "any.gpu.w1", manifest=m1)] == [t1]

    # Register tx2 FIRST, write a MODIFIED orphan page at exact proposed_rev2, then publish tx2 at same rev.
    tx2 = kernel.TxId("tx-int-retry-mod")
    _register_pending(proj_store, scope, tx2, subject_id=t2.value)
    fence1 = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence1 is not None
    proposed_rev2 = max(m1.rev + 1, fence1.rev.value + 1)
    orphan2 = rl.write_bucket_pages(
        cow, fence1.scope_incarnation.value, addr, proposed_rev2, [BucketEntry(1, t1, 1, 1, 0)]
    )
    orphan2_path = owner_dir / orphan2.page_refs[0].page_path
    assert orphan2_path.is_file()
    assert (
        ready_index.apply_ready_deltas(
            scope, tx2, [_upsert_delta(tx2, t2, queue_rank=2, source_task_rev=1)], actor=_actor()
        )
        == "published"
    )
    m2 = ready_index.read_owner_manifest(scope)
    assert m2 is not None and m2.rev == proposed_rev2
    assert m2.buckets["any.gpu.w1"].revision == proposed_rev2
    assert orphan2_path.is_file()
    assert owner_dir / m2.buckets["any.gpu.w1"].page_refs[0].page_path != orphan2_path
    assert [e.task_id for e in ready_index.iter_bucket_entries(scope, "any.gpu.w1", manifest=m2)] == [t1, t2]

    # Concurrent fence/manifest advance before compaction acquires PROJECTION_LEAF(90) MUST raise ConflictError.
    m_now = ready_index.read_owner_manifest(scope)
    assert m_now is not None
    stale_entries = list(ready_index.iter_bucket_entries(scope, "any.gpu.w1", manifest=m_now))
    pub = ready_index._pub()
    orig_commit = pub.commit_rebuild
    bumped = False

    def _race_commit(*args, **kwargs):
        nonlocal bumped
        bumped = True
        _register_pending(proj_store, scope, kernel.TxId("tx-race-bump"), subject_id=t1.value)
        return orig_commit(*args, **kwargs)

    monkeypatch.setattr(pub, "commit_rebuild", _race_commit)
    with pytest.raises(kernel.ConflictError) as exc_info:
        ready_index.compact_stale_prefix(
            scope,
            "any.gpu.w1",
            dead_entries=stale_entries,
            expected_bucket_rev=m_now.buckets["any.gpu.w1"].revision,
            actor=_actor(),
            force=True,
        )
    assert exc_info.value.code in {"ready_fence_changed", "scope_fence_revision_conflict"}
    assert bumped is True


def test_compact_records_deletion_floors_blocking_stale_resurrection(tmp_path: Path) -> None:
    """P1 #3: compacting stale entries while pending intents exist records deletion_floors blocking rev<=8."""
    _layout, _store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-flr-init")
    bname = "any.gpu.w1"

    ids = [_task_id(300 + i) for i in range(20)]
    tx_seed = kernel.TxId("tx-flr-seed")
    _register_pending(proj_store, scope, tx_seed)
    deltas = [_upsert_delta(tx_seed, tid, queue_rank=i, source_task_rev=8) for i, tid in enumerate(ids)]
    assert ready_index.apply_ready_deltas(scope, tx_seed, deltas, actor=_actor()) == "published"

    manifest0 = ready_index.read_owner_manifest(scope)
    assert manifest0 is not None
    seeded = list(ready_index.iter_bucket_entries(scope, bname, manifest=manifest0))

    # Keep a pending intent open while compacting so deletion_floors must be retained.
    tx_hold = kernel.TxId("tx-flr-hold")
    _register_pending(proj_store, scope, tx_hold)
    assert (
        ready_index.compact_stale_prefix(
            scope, bname, dead_entries=seeded[:READY_STALE_PREFIX_COMPACT_THRESHOLD], actor=_actor()
        )
        is True
    )
    after_cmp = ready_index.read_owner_manifest(scope)
    assert after_cmp is not None
    victim = ids[0]
    assert victim.value in after_cmp.deletion_floors
    assert after_cmp.deletion_floors[victim.value].rev == (8,)
    assert after_cmp.deletion_floors[victim.value].tombstone_bit == 0

    # Delayed upserts at rev 7 and rev 8 MUST be suppressed (no resurrection).
    for stale_rev in (7, 8):
        tx_late = kernel.TxId(f"tx-flr-late-{stale_rev}")
        _register_pending(proj_store, scope, tx_late, subject_id=victim.value)
        assert (
            ready_index.apply_ready_deltas(
                scope,
                tx_late,
                [_upsert_delta(tx_late, victim, queue_rank=0, source_task_rev=stale_rev)],
                actor=_actor(),
            )
            == "noop_monotonic"
        )
    assert victim not in [e.task_id for e in ready_index.iter_bucket_entries(scope, bname)]

    # Newer upsert at rev 9 succeeds and inserts normally.
    tx_new = kernel.TxId("tx-flr-new-9")
    _register_pending(proj_store, scope, tx_new, subject_id=victim.value)
    assert (
        ready_index.apply_ready_deltas(
            scope, tx_new, [_upsert_delta(tx_new, victim, queue_rank=0, source_task_rev=9)], actor=_actor()
        )
        == "published"
    )
    assert victim in [e.task_id for e in ready_index.iter_bucket_entries(scope, bname)]

    # Clearing the last pending tx clears all deletion_floors cleanly.
    assert ready_index.apply_ready_deltas(scope, tx_hold, [], actor=_actor()) == "published"
    final_m = ready_index.read_owner_manifest(scope)
    assert final_m is not None and final_m.deletion_floors == {}


def test_large_subset_and_multiwidth_manifest_spills_under_64kib(tmp_path: Path) -> None:
    """P1 #4: 64 subsets × 4 widths = 256 buckets with 20-char machine names spill catalog pages within 64 KiB."""
    layout, store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-spl-init")

    tx_id = kernel.TxId("tx-spl-256")
    _register_pending(proj_store, scope, tx_id)
    deltas = []
    expected_subs = set()
    seq = 1
    for s_idx in range(MAX_SUBSETS_PER_OWNER):
        m_pair = (f"long-node-{s_idx:03d}-aaa1", f"long-node-{s_idx:03d}-bbb2")
        ekey, sid, norm = eligibility_key_for_machines(m_pair)
        expected_subs.add(sid)
        for width in (1, 2, 4, 8):
            deltas.append(
                _upsert_delta(
                    tx_id,
                    _task_id(seq),
                    queue_rank=seq,
                    source_task_rev=1,
                    eligibility_key=ekey,
                    width=width,
                    machines=norm,
                )
            )
            seq += 1
    assert ready_index.apply_ready_deltas(scope, tx_id, deltas, actor=_actor()) == "published"

    fence = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None and fence.view_root is not None
    owner_dir = ready_owner_dir(layout, "standalone")
    assert (owner_dir / fence.view_root).stat().st_size <= COW_MANIFEST_MAX_BYTES

    cow = CowPageStore(owner_dir, project_id=_PROJECT_ID, domain="ready", scope_key=scope, storage=store)
    raw = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
    assert "bucket_catalog_refs" in raw and raw["buckets"] == {}
    assert raw["page_index_mode"] == "two_level"

    with storage.read_only_guard():
        manifest = ready_index.read_owner_manifest(scope)
        assert manifest is not None
        assert set(manifest.subsets) == expected_subs
        assert len(manifest.buckets) == MAX_SUBSETS_PER_OWNER * 4


def test_replace_subset_at_64_limit_succeeds_and_65th_active_rejected(tmp_path: Path) -> None:
    """P2 #9: replacing the last task in subset 0 with subset 65 in one batch succeeds at 64 active subsets."""
    _layout, _store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-rep-init")

    tx_seed = kernel.TxId("tx-rep-64")
    _register_pending(proj_store, scope, tx_seed)
    sub_ids: list[str] = []
    seed_deltas = []
    for idx in range(MAX_SUBSETS_PER_OWNER):
        ekey, sid, norm = eligibility_key_for_machines((f"s{idx:02d}-a", f"s{idx:02d}-b"))
        assert sid is not None
        sub_ids.append(sid)
        seed_deltas.append(
            _upsert_delta(
                tx_seed, _task_id(idx + 1), queue_rank=idx, source_task_rev=1, eligibility_key=ekey, machines=norm
            )
        )
    assert ready_index.apply_ready_deltas(scope, tx_seed, seed_deltas, actor=_actor()) == "published"

    # Replace subset 0's sole task with a new task in subset 65 in the SAME delta batch.
    ekey_65, sid_65, norm_65 = eligibility_key_for_machines(("new-sub-a", "new-sub-b"))
    assert sid_65 is not None
    tx_swap = kernel.TxId("tx-rep-swap")
    _register_pending(proj_store, scope, tx_swap)
    swap_deltas = [
        _delete_delta(tx_swap, _task_id(1), source_task_rev=2),
        _upsert_delta(
            tx_swap, _task_id(500), queue_rank=500, source_task_rev=1, eligibility_key=ekey_65, machines=norm_65
        ),
    ]
    assert ready_index.apply_ready_deltas(scope, tx_swap, swap_deltas, actor=_actor()) == "published"
    manifest = ready_index.read_owner_manifest(scope)
    assert manifest is not None
    assert len(manifest.subsets) == MAX_SUBSETS_PER_OWNER
    assert sub_ids[0] not in manifest.subsets and sid_65 in manifest.subsets

    # Adding a 65th active subset without freeing one MUST still raise ProjectionUnavailableError.
    ekey_66, _sid_66, norm_66 = eligibility_key_for_machines(("extra-sub-a", "extra-sub-b"))
    tx_over = kernel.TxId("tx-rep-over")
    _register_pending(proj_store, scope, tx_over)
    with pytest.raises(ProjectionUnavailableError, match="MAX_SUBSETS_PER_OWNER"):
        ready_index.apply_ready_deltas(
            scope,
            tx_over,
            [
                _upsert_delta(
                    tx_over, _task_id(501), queue_rank=501, source_task_rev=1, eligibility_key=ekey_66, machines=norm_66
                )
            ],
            actor=_actor(),
        )


def test_large_deletion_floors_spill_under_64kib(tmp_path: Path) -> None:
    """R3 P1 #3: >=2,000 deletion floors spill into CoW catalog pages within the 64 KiB manifest cap."""
    layout, store, proj_store, _ts, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-flr-big-init")
    bname = "any.gpu.w1"

    total = 2_016
    ids = [_task_id(10_000 + i) for i in range(total)]
    tx_seed = kernel.TxId("tx-flr-big-seed")
    _register_pending(proj_store, scope, tx_seed)
    seed_deltas = [_upsert_delta(tx_seed, tid, queue_rank=i, source_task_rev=5) for i, tid in enumerate(ids)]
    assert ready_index.apply_ready_deltas(scope, tx_seed, seed_deltas, actor=_actor()) == "published"

    manifest0 = ready_index.read_owner_manifest(scope)
    assert manifest0 is not None
    seeded = list(ready_index.iter_bucket_entries(scope, bname, manifest=manifest0))
    assert len(seeded) == total

    # Keep a pending intent open so all 2,000 compacted deletion floors must persist.
    tx_hold = kernel.TxId("tx-flr-big-hold")
    _register_pending(proj_store, scope, tx_hold)
    dead_batch = seeded[:2_000]
    assert ready_index.compact_stale_prefix(scope, bname, dead_entries=dead_batch, actor=_actor()) is True

    fence = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None and fence.view_root is not None
    owner_dir = ready_owner_dir(layout, "group.train-grp")
    assert (owner_dir / fence.view_root).stat().st_size <= COW_MANIFEST_MAX_BYTES

    cow = CowPageStore(owner_dir, project_id=_PROJECT_ID, domain="ready", scope_key=scope, storage=store)
    raw = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
    assert "deletion_floor_refs" in raw and raw["deletion_floors"] == {}
    assert raw["buckets"] != {}  # Small bucket catalog stays inline when floors are what pushed size over threshold.

    with storage.read_only_guard():
        manifest = ready_index.read_owner_manifest(scope)
        assert manifest is not None
        assert len(manifest.deletion_floors) == 2_000
        assert all(manifest.deletion_floors[e.task_id.value].rev == (5,) for e in dead_batch)
        assert [e.task_id for e in ready_index.iter_bucket_entries(scope, bname, manifest=manifest)] == ids[2_000:]

    # A delayed older upsert for one of the 2,000 compacted tasks MUST still be blocked by spilled floors.
    victim = ids[1_500]
    tx_late = kernel.TxId("tx-flr-big-late")
    _register_pending(proj_store, scope, tx_late, subject_id=victim.value)
    assert (
        ready_index.apply_ready_deltas(
            scope, tx_late, [_upsert_delta(tx_late, victim, queue_rank=0, source_task_rev=5)], actor=_actor()
        )
        == "noop_monotonic"
    )
    assert victim not in [e.task_id for e in ready_index.iter_bucket_entries(scope, bname)]

    # Publishing another delta while pending intent remains preserves spilled floors; closing tx_hold clears them.
    fresh = _task_id(99_999)
    tx_mid = kernel.TxId("tx-flr-big-mid")
    _register_pending(proj_store, scope, tx_mid, subject_id=fresh.value)
    assert (
        ready_index.apply_ready_deltas(
            scope, tx_mid, [_upsert_delta(tx_mid, fresh, queue_rank=9_999, source_task_rev=1)], actor=_actor()
        )
        == "published"
    )
    mid_m = ready_index.read_owner_manifest(scope)
    assert mid_m is not None and len(mid_m.deletion_floors) == 2_000

    assert ready_index.apply_ready_deltas(scope, tx_hold, [], actor=_actor()) == "published"
    final_m = ready_index.read_owner_manifest(scope)
    assert final_m is not None and final_m.deletion_floors == {}


def test_clearable_dependency_wakeup_checks_tombstone_final_task_rev(tmp_path: Path) -> None:
    """P2 #11: dependency_wakeup recovery must require tombstone.final_task_rev >= min_source_rev."""
    from qqtools.plugins.qexp.projections.ready.index import _clearable

    _layout, _store, proj_store, _ts, _ptx, _ready_index = _setup_env(tmp_path)
    tid = _task_id(4242)
    tomb = project.TaskTombstone(
        task_id=tid,
        cleanup_obligation_id=kernel.OperationId("obl-tomb-rev"),
        cleaned_at=_UTC_STR,
        cleaned_by_machine=kernel.MachineName("m1"),
        final_task_rev=kernel.Revision(3),
        required_machines=(kernel.MachineName("m1"),),
        last_attempt_number=1,
        fencing_epoch=1,
    )

    class _FakeReader:
        def read_task_tombstone(self, _tid: kernel.TaskId, *, ensure_durable: bool = True) -> project.TaskTombstone:
            del ensure_durable
            return tomb

        def read_task(self, _tid: kernel.TaskId, *, ensure_durable: bool = True) -> None:
            del ensure_durable
            return None

    low_intent = project.PendingTxIntent(
        tx_id=kernel.TxId("wake-rev-3"),
        entity_kind="dependency",
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=tid.value,
        min_source_rev=3,
        expected_graph_rev=None,
        permanent_delete=False,
        op_kind="dependency_wakeup",
        registered_at=_UTC_STR,
    )
    high_intent = project.PendingTxIntent(
        tx_id=kernel.TxId("wake-rev-4"),
        entity_kind="dependency",
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=tid.value,
        min_source_rev=4,
        expected_graph_rev=None,
        permanent_delete=False,
        op_kind="dependency_wakeup",
        registered_at=_UTC_STR,
    )
    assert _clearable(_FakeReader(), low_intent, {}) is True  # type: ignore[arg-type]
    assert _clearable(_FakeReader(), high_intent, {}) is False  # type: ignore[arg-type]
    del proj_store


def _put_group_cell(
    proj_store: project.ProjectStore,
    group_name: kernel.GroupName,
    *,
    epoch_label: str = "epoch-1",
    worker_set_epoch: int = 1,
    updated_at: str = _UTC_STR,
) -> project.GroupAggregate:
    gstore = project.GroupCellStore(
        proj_store.layout,
        storage=proj_store._storage,
        locks=proj_store.locks,
    )
    locks = proj_store.locks
    worker = project.GroupWorkerEntry(
        state="active",
        scheduling_role="primary",
        gpu_limit_gpus=None,
        state_epoch=worker_set_epoch,
    )
    with locks.shared(locks.schema_key(), create=False):
        with locks.exclusive(locks.group_key(group_name)):
            existing = gstore.read_group(group_name, ensure_durable=True)
            prev_rev = 0 if existing is None else existing.rev.value
            tx_id = kernel.TxId(f"grp-{epoch_label}")
            payload = gstore.prepare_group_write(
                group_name=group_name,
                tx_id=tx_id,
                dispatch_state="active",
                dispatch_epoch=1,
                worker_set_epoch=worker_set_epoch,
                next_seq=1 if existing is None else existing.next_seq,
                worker_set={_MACHINE_A.value: worker},
                updated_at=updated_at,
                actor=_actor(kernel.PrincipalKind.CLI),
            )
            cell = gstore.cell(group_name)
            cell.cas_publish(
                prev_rev,
                payload,
                tx_id=tx_id.value,
                commit_nonce=f"nonce-{epoch_label}",
                causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                    head_rev, prev_rev + 1, nonce
                ),
                expected_incarnation=None if existing is None else existing.cell_incarnation.value,
            )
            saved = gstore.read_group(group_name, ensure_durable=True)
    assert saved is not None
    return saved


def _clean_ready_catalog(proj_store: project.ProjectStore) -> None:
    cat_scope = kernel.ScopeKey("ready:catalog")
    cat = proj_store.reader.read_scope_fence(cat_scope, ensure_durable=True)
    if cat is None or cat.pending_empty:
        return
    with proj_store.locks.shared(proj_store.locks.schema_key(), create=False):
        with proj_store.locks.exclusive(proj_store.locks.scope_key(cat_scope)):
            proj_store.commit_scope_rebuild(
                project.CommitScopeRebuildRequest(
                    scope_key=cat_scope,
                    expected_rev=kernel.ExpectedRevision(cat.rev),
                    tx_id=kernel.TxId(f"cat-clean-{cat.rev.value}"),
                    covered_rev=cat.rev.value + 1,
                    scope_incarnation=cat.scope_incarnation,
                    clear_tx_ids=tuple(it.tx_id for it in cat.pending.values()),
                    updated_at=_UTC,
                ),
                actor=_actor(),
            )


def _fresh_budget(
    *,
    items_limit: int = 8,
    operations_limit: int = 32,
    bytes_limit: int = 512 * 1024,
    soft_deadline_ms: int = 5_000,
) -> kernel.WorkBudget:
    t = [0]

    def _clock_ns() -> int:
        t[0] += 1_000
        return t[0]

    policy = kernel.WorkBudgetPolicy(
        items_limit=items_limit,
        operations_limit=operations_limit,
        bytes_limit=bytes_limit,
        soft_deadline_ms=soft_deadline_ms,
        minimum_batch_size=1,
        initial_batch_size=min(2, items_limit),
    )
    return kernel.WorkBudget(policy, clock_ns=_clock_ns)


def test_rebuild_owner_step_resumable_parity_and_invisibility(tmp_path: Path) -> None:
    """N05 W3-A: multi-turn resumable rebuild_owner_step stays O(1) cursor, invisible until publish, exact parity."""
    from qqtools.plugins.qexp.projections.ready.index import ReadyRebuildCursor

    layout, _store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-step-init")

    # Seed mixed tasks across standalone subsets (2+ machines), plus paused/running exclusions.
    _put_task(task_store, ptx, _task_id(1), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=30, gpus=1)
    _put_task(task_store, ptx, _task_id(2), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=5, gpus=1)
    _put_task(task_store, ptx, _task_id(3), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=12, gpus=2)
    _put_task(task_store, ptx, _task_id(4), group_name=None, machines=(_MACHINE_A, _MACHINE_C), queue_rank=7, gpus=2)
    _put_task(
        task_store,
        ptx,
        _task_id(5),
        group_name=None,
        machines=(_MACHINE_B, _MACHINE_C),
        queue_rank=2,
        lane=kernel.Lane.CPU,
        gpus=0,
        cpus=4,
    )
    _put_task(
        task_store, ptx, _task_id(6), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=1, paused=True
    )
    _put_task(
        task_store,
        ptx,
        _task_id(7),
        group_name=None,
        machines=(_MACHINE_A, _MACHINE_B),
        queue_rank=1,
        phase="running",
    )

    # Run baseline full rebuild on a twin project for exact parity comparison.
    _l2, _s2, ps2, ts2, ptx2, ri2 = _setup_env(tmp_path / "twin-step")
    _init_scope_fence(ps2, scope, tx_id="tx-step-init")
    _put_task(ts2, ptx2, _task_id(1), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=30, gpus=1)
    _put_task(ts2, ptx2, _task_id(2), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=5, gpus=1)
    _put_task(ts2, ptx2, _task_id(3), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=12, gpus=2)
    _put_task(ts2, ptx2, _task_id(4), group_name=None, machines=(_MACHINE_A, _MACHINE_C), queue_rank=7, gpus=2)
    _put_task(
        ts2,
        ptx2,
        _task_id(5),
        group_name=None,
        machines=(_MACHINE_B, _MACHINE_C),
        queue_rank=2,
        lane=kernel.Lane.CPU,
        gpus=0,
        cpus=4,
    )
    _put_task(ts2, ptx2, _task_id(6), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=1, paused=True)
    _put_task(ts2, ptx2, _task_id(7), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=1, phase="running")
    ri2.rebuild_owner(scope, actor=_actor(), updated_at=_UTC)
    expected_manifest = ri2.read_owner_manifest(scope)
    assert expected_manifest is not None

    # Clean initial live view must stay invisible throughout all incomplete steps.
    before_manifest = ready_index.read_owner_manifest(scope)
    assert before_manifest is None

    # Run resumable step-by-step rebuild with tight per-turn budget and cursor round-trip.
    raw_cursor: dict[str, object] | None = None
    seen_phases: list[str] = []
    turns = 0
    final_res = None
    while turns < 80:
        turns += 1
        budget = _fresh_budget(items_limit=2, operations_limit=64, bytes_limit=512 * 1024)
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=budget,
            cursor=None if raw_cursor is None else ReadyRebuildCursor.from_dict(raw_cursor),
            scan_batch_size=2,
            checkpoint_refs=2,
            updated_at=_UTC,
        )
        snap = budget.snapshot()
        assert snap.operations_consumed <= budget.policy.operations_limit
        assert snap.bytes_consumed <= budget.policy.bytes_limit
        assert snap.operations_consumed >= 1
        assert snap.bytes_consumed > 0
        if res.status == "complete":
            final_res = res
            break
        assert res.status == "incomplete"
        assert res.cursor is not None
        raw_cursor = res.cursor.to_dict()
        # Cursor must stay strictly O(1) small (no task lists or rebuild dicts embedded).
        assert len(storage.canonical_json_bytes(raw_cursor)) < 2_048
        seen_phases.append(str(raw_cursor["phase"]))
        # Partial candidate pages remain strictly invisible to readers before publish.
        with storage.read_only_guard():
            assert ready_index.read_owner_manifest(scope) is None

    assert final_res is not None and final_res.status == "complete"
    assert final_res.rebuild_result is not None
    assert final_res.cursor is None
    for required_phase in ("scan", "merge", "emit", "finalize", "publish"):
        assert required_phase in seen_phases, f"missing phase {required_phase} in {seen_phases}"

    _clean_ready_catalog(proj_store)
    with storage.read_only_guard():
        actual_manifest = ready_index.read_owner_manifest(scope)
        assert actual_manifest is not None
        assert dict(actual_manifest.subsets) == dict(expected_manifest.subsets)
        assert list(actual_manifest.buckets) == list(expected_manifest.buckets)
        for bname in expected_manifest.buckets:
            exp_entries = list(ri2.iter_bucket_entries(scope, bname, manifest=expected_manifest))
            act_entries = list(ready_index.iter_bucket_entries(scope, bname, manifest=actual_manifest))
            assert act_entries == exp_entries
        # Canonical 2-tuple bounds on ReadyOwnerManifest page_refs (ReadySelector compatible).
        for bname, meta in actual_manifest.buckets.items():
            for pref in meta.page_refs:
                assert len(pref.min_key) == 2 and len(pref.max_key) == 2, f"{bname}: {pref.min_key!r}"
        # Binary search relative position works on normalized 2-tuple candidate page keys.
        ab_key, _ab_sid, _ = eligibility_key_for_machines((_MACHINE_A, _MACHINE_B))
        assert (
            ready_index.compute_task_relative_position(
                scope, f"{ab_key}.gpu.w1", _task_id(1), target_rank=30, max_page_reads=2, manifest=actual_manifest
            )
            == 1
        )
        health = ready_index.check_health_readonly(scope)
        assert health.healthy is True
        assert health.coverage.state is CoverageState.VERIFIED
        assert health.coverage.verdict is kernel.ProofVerdict.VERIFIED
    del layout


def test_rebuild_owner_step_concurrent_scope_mutation_conflicts_and_reclaims(tmp_path: Path) -> None:
    """N05 W3-A: concurrent ScopeEvidence mutation mid-rebuild refuses publish and reclaims candidate."""
    from qqtools.plugins.qexp.projections.ready.index import ReadyRebuildCursor

    layout, store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-conc-init")
    # Seed tasks owned by ready:standalone (multi-machine subset placement).
    _put_task(task_store, ptx, _task_id(1), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=10)
    _put_task(task_store, ptx, _task_id(2), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=20)

    cow = CowPageStore(
        ready_owner_dir(layout, "standalone"),
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=scope,
        storage=store,
    )

    # Advance until right before publish.
    cur: ReadyRebuildCursor | None = None
    cand_gen: str | None = None
    for _ in range(20):
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=16, operations_limit=64),
            cursor=cur,
            updated_at=_UTC,
        )
        assert res.status == "incomplete" and res.cursor is not None
        cur = res.cursor
        cand_gen = cur.candidate.candidate_gen
        if cur.phase == "publish":
            break
    assert cur is not None and cur.phase == "publish" and cand_gen is not None
    assert cand_gen in cow.list_candidates()

    # Mutate task/scope concurrently before publish executes (bump the owning ready ScopeFence as real writes do).
    _put_task(task_store, ptx, _task_id(3), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=1)
    _register_pending(proj_store, scope, kernel.TxId("tx-conc-mutate"), subject_id=_task_id(3).value)

    conflict_res = ready_index.rebuild_owner_step(
        scope,
        actor=_actor(),
        budget=_fresh_budget(items_limit=16, operations_limit=64),
        cursor=cur,
        updated_at=_UTC,
    )
    assert conflict_res.status == "conflict"
    assert conflict_res.candidate_reclaimed is True
    assert conflict_res.conflict_code == "scope_evidence_changed"
    assert cand_gen not in cow.list_candidates()
    assert ready_index.read_owner_manifest(scope) is None


def test_rebuild_owner_step_group_epoch_preserved_and_change_rejected(tmp_path: Path) -> None:
    """N05 W3-A: group rebuild records group_epoch_digest and rejects stale candidate if group epoch changes."""
    from qqtools.plugins.qexp.projections.ready.index import ReadyRebuildCursor

    layout, store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:group.train-grp")
    _init_scope_fence(proj_store, scope, tx_id="tx-grp-step-init")
    grp1 = _put_group_cell(proj_store, _GROUP, epoch_label="e1")
    _put_task(task_store, ptx, _task_id(1), group_name=_GROUP, queue_rank=5)

    # 1. Happy path preserves group_epoch_digest in ScopeFence.domain_meta.
    cur: ReadyRebuildCursor | None = None
    final = None
    for _ in range(20):
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=16, operations_limit=64),
            cursor=cur,
            updated_at=_UTC,
        )
        if res.status == "complete":
            final = res
            break
        assert res.status == "incomplete" and res.cursor is not None
        cur = res.cursor
    assert final is not None and final.rebuild_result is not None
    assert final.rebuild_result.snapshot.domain_meta.get("group_epoch_digest") == grp1.group_epoch_digest.value

    # 2. Epoch change mid-rebuild causes conflict and reclaims candidate.
    cow = CowPageStore(
        ready_owner_dir(layout, "group.train-grp"),
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=scope,
        storage=store,
    )
    cur2: ReadyRebuildCursor | None = None
    cand_gen2: str | None = None
    for _ in range(20):
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=16, operations_limit=64),
            cursor=cur2,
            updated_at=_UTC,
        )
        assert res.status == "incomplete" and res.cursor is not None
        cur2 = res.cursor
        cand_gen2 = cur2.candidate.candidate_gen
        if cur2.phase == "publish":
            break
    assert cur2 is not None and cur2.phase == "publish" and cand_gen2 is not None

    # Bump group epoch digest without touching ready scope fence.
    _put_group_cell(proj_store, _GROUP, epoch_label="e2", worker_set_epoch=2)
    conflict_res = ready_index.rebuild_owner_step(
        scope,
        actor=_actor(),
        budget=_fresh_budget(items_limit=16, operations_limit=64),
        cursor=cur2,
        updated_at=_UTC,
    )
    assert conflict_res.status == "conflict"
    assert conflict_res.conflict_code == "group_epoch_changed"
    assert conflict_res.candidate_reclaimed is True
    assert cand_gen2 not in cow.list_candidates()
    fence_after = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_after is not None
    assert fence_after.domain_meta.get("group_epoch_digest") == grp1.group_epoch_digest.value


def test_rebuild_owner_step_dir_stamp_changed_conflicts_and_reclaims(tmp_path: Path) -> None:
    """N05 W3-A: tasks_dir stamp change during resumable scan fails closed and reclaims candidate."""
    layout, store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-stamp-init")
    _put_task(task_store, ptx, _task_id(1), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=1)
    _put_task(task_store, ptx, _task_id(2), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=2)
    _put_task(task_store, ptx, _task_id(3), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=3)

    cow = CowPageStore(
        ready_owner_dir(layout, "standalone"),
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=scope,
        storage=store,
    )
    res1 = ready_index.rebuild_owner_step(
        scope,
        actor=_actor(),
        budget=_fresh_budget(items_limit=1, operations_limit=64),
        scan_batch_size=1,
        updated_at=_UTC,
    )
    assert res1.status == "incomplete" and res1.cursor is not None
    assert res1.cursor.phase == "scan" and res1.cursor.dir_stamp is not None
    cand_gen = res1.cursor.candidate.candidate_gen
    assert cand_gen in cow.list_candidates()

    # Mutate tasks directory (adds new entry, bumping ctime_ns in DirectoryStamp).
    _put_task(task_store, ptx, _task_id(4), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=4)

    res2 = ready_index.rebuild_owner_step(
        scope,
        actor=_actor(),
        budget=_fresh_budget(items_limit=1, operations_limit=64),
        cursor=res1.cursor,
        scan_batch_size=1,
        updated_at=_UTC,
    )
    assert res2.status == "conflict"
    assert res2.conflict_code == "tasks_dir_changed"
    assert res2.candidate_reclaimed is True
    assert cand_gen not in cow.list_candidates()


def test_rebuild_owner_step_pending_task_not_cleared_from_post_scan_advance(tmp_path: Path) -> None:
    """N05 W3-A: pending intent requiring rev 2 is NOT cleared even if task advances to rev 2 after scan."""
    from qqtools.plugins.qexp.projections.ready.index import ReadyRebuildCursor

    _layout, _store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-pnd-init")
    tid = _task_id(1)
    t_r1 = _put_task(task_store, ptx, tid, group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=10)
    assert t_r1.rev is not None and t_r1.rev.value == 1

    # Register pending intent expecting rev >= 2 while task is still at rev 1.
    tx_high = kernel.TxId("tx-pnd-needs-r2")
    _register_pending(proj_store, scope, tx_high, subject_id=tid.value, min_source_rev=2)

    # Scan completes and records observed rev=1.
    cur: ReadyRebuildCursor | None = None
    for _ in range(15):
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=16, operations_limit=64),
            cursor=cur,
            updated_at=_UTC,
        )
        assert res.status == "incomplete" and res.cursor is not None
        cur = res.cursor
        if cur.phase == "publish":
            break
    assert cur is not None and cur.phase == "publish"

    # Advance task to rev 2 in authoritative storage WITHOUT bumping ready scope fence (simulates post-scan advance).
    task_store.publish_task_via_tx(
        ptx,
        tid,
        expected_rev=kernel.ExpectedRevision(t_r1.rev),
        tx_id=kernel.TxId("tx-advance-r2"),
        build_update=_bump_rank_update(tid, 1),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )

    final_res = None
    for _ in range(5):
        final_res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=16, operations_limit=64),
            cursor=cur,
            updated_at=_UTC,
        )
        if final_res.status == "complete":
            break
        assert final_res.status == "incomplete" and final_res.cursor is not None
        cur = final_res.cursor
    assert final_res is not None and final_res.status == "complete"

    # tx-pnd-needs-r2 MUST still remain pending because candidate only observed rev 1.
    fence = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None
    assert tx_high.value in fence.pending


def prev_is_model(obj: object) -> bool:
    return hasattr(obj, "model_copy")


def _bump_rank_update(tid: kernel.TaskId, new_rank: int):
    from dataclasses import replace as _dc_replace

    def _build(cur: TaskAggregate):
        updated = _dc_replace(cur, scheduling=_dc_replace(cur.scheduling, queue_rank=new_rank))
        return updated, (lambda: None), ()

    del tid
    return _build


def test_rebuild_owner_step_multibatch_pending_obs_no_collision(tmp_path: Path) -> None:
    """N05 W3-A: multiple scan batches hitting pending subjects write sequential immutable pending_obs pages."""
    from qqtools.plugins.qexp.projections.ready.index import ReadyRebuildCursor

    _layout, _store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-mb-init")
    t1, t2 = _task_id(1), _task_id(2)
    _put_task(task_store, ptx, t1, group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=1)
    _put_task(task_store, ptx, t2, group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=2)
    _register_pending(proj_store, scope, kernel.TxId("tx-mb-1"), subject_id=t1.value, min_source_rev=1)
    _register_pending(proj_store, scope, kernel.TxId("tx-mb-2"), subject_id=t2.value, min_source_rev=1)

    cur: ReadyRebuildCursor | None = None
    final_res = None
    for _ in range(40):
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=1, operations_limit=64),
            cursor=cur,
            scan_batch_size=1,
            updated_at=_UTC,
        )
        if res.status == "complete":
            final_res = res
            break
        assert res.status == "incomplete" and res.cursor is not None
        cur = res.cursor
    assert final_res is not None and final_res.status == "complete"
    fence = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None
    assert fence.pending_empty


def test_rebuild_owner_step_invalid_cursor_phase_invariants_rejected(tmp_path: Path) -> None:
    """N05 W3-A: ReadyRebuildCursor rejects inconsistent phase/count/candidate states."""
    from dataclasses import replace

    from qqtools.plugins.qexp.projections.ready.index import ReadyRebuildCursor

    _layout, _store, proj_store, _task_store, _ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-inv-init")

    res = ready_index.rebuild_owner_step(
        scope,
        actor=_actor(),
        budget=_fresh_budget(items_limit=4, operations_limit=64),
        updated_at=_UTC,
    )
    assert res.status == "incomplete" and res.cursor is not None
    base = res.cursor.to_dict()

    with pytest.raises(kernel.ValidationError, match="merge phase requires at least 2"):
        replace(res.cursor, phase="merge", scan_done=True, run_head=0, run_tail=1)
    with pytest.raises(kernel.ValidationError, match="emit phase requires exactly 1"):
        replace(res.cursor, phase="emit", scan_done=True, run_head=0, run_tail=0)
    with pytest.raises(kernel.ValidationError, match="finalize phase requires all runs emitted"):
        replace(res.cursor, phase="finalize", scan_done=True, run_head=0, run_tail=1, emit_done=False)
    with pytest.raises(kernel.ValidationError, match="emit_bucket_count"):
        replace(res.cursor, phase="finalize", scan_done=True, run_head=0, run_tail=0, emit_bucket_count=1)
    with pytest.raises(kernel.ValidationError, match="publish phase requires finalized candidate"):
        replace(res.cursor, phase="publish")
    with pytest.raises(kernel.ValidationError, match="emit_done requires emit_run_page"):
        replace(res.cursor, emit_done=True, emit_run_page=0, emit_run_total_pages=2)
    assert ReadyRebuildCursor.from_dict(base) == res.cursor


def test_rebuild_owner_step_tight_budget_convergence_and_stale_replay(tmp_path: Path) -> None:
    """N05 W3-A: unchanged tight budget (ops=16, bytes=256 KiB) converges; stale replay preserves live gen."""
    from qqtools.plugins.qexp.projections.ready.index import MIN_REBUILD_STEP_OPS, ReadyRebuildCursor

    _layout, _store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-tight-init")
    for i in range(1, 7):
        _put_task(
            task_store,
            ptx,
            _task_id(i),
            group_name=None,
            machines=(_MACHINE_A, _MACHINE_B),
            queue_rank=20 - i,
        )

    # Budget below MIN_REBUILD_STEP_OPS fails closed.
    with pytest.raises(kernel.ValidationError) as exc_info:
        ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=1, operations_limit=MIN_REBUILD_STEP_OPS - 1, bytes_limit=256 * 1024),
            updated_at=_UTC,
        )
    assert exc_info.value.code == "budget_too_small"

    raw_cursor: dict[str, object] | None = None
    last_publish_cursor: ReadyRebuildCursor | None = None
    exhausted_turns = 0
    seen_phases: list[str] = []
    final_res = None
    for _ in range(120):
        budget = _fresh_budget(items_limit=1, operations_limit=MIN_REBUILD_STEP_OPS, bytes_limit=256 * 1024)
        cur = None if raw_cursor is None else ReadyRebuildCursor.from_dict(raw_cursor)
        if cur is not None and cur.phase == "publish":
            last_publish_cursor = cur
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=budget,
            cursor=cur,
            updated_at=_UTC,
        )
        if res.exhaustion_reason is not None:
            exhausted_turns += 1
        assert budget.snapshot().bytes_consumed > 0
        if res.status == "complete":
            final_res = res
            break
        assert res.status == "incomplete" and res.cursor is not None
        raw_cursor = res.cursor.to_dict()
        seen_phases.append(str(raw_cursor["phase"]))

    assert final_res is not None and final_res.status == "complete"
    assert exhausted_turns > 0
    for phase in ("scan", "merge", "emit", "finalize", "publish"):
        assert phase in seen_phases
    assert last_publish_cursor is not None

    # Replaying the published cursor returns conflict with candidate_reclaimed=False and keeps live manifest intact.
    replay_res = ready_index.rebuild_owner_step(
        scope,
        actor=_actor(),
        budget=_fresh_budget(items_limit=4, operations_limit=MIN_REBUILD_STEP_OPS, bytes_limit=256 * 1024),
        cursor=last_publish_cursor,
        updated_at=_UTC,
    )
    assert replay_res.status == "conflict"
    assert replay_res.candidate_reclaimed is False
    live_m = ready_index.read_owner_manifest(scope)
    assert live_m is not None and live_m.buckets
    assert sum(m.entry_count for m in live_m.buckets.values()) == 6


def test_rebuild_owner_step_tombstone_only_pending_missing_tasks_dir(tmp_path: Path) -> None:
    """N05 W3-A: tombstone-only pending subject reconciles even when tasks_dir does not exist."""
    from qqtools.plugins.qexp.projections.ready.index import ReadyRebuildCursor

    layout, store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    del store, ptx
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-tomb-init")
    tid = _task_id(77)
    tomb = project.TaskTombstone(
        task_id=tid,
        cleanup_obligation_id=kernel.OperationId("obl-tomb-only"),
        cleaned_at=_UTC_STR,
        cleaned_by_machine=_MACHINE_A,
        final_task_rev=kernel.Revision(3),
        required_machines=(_MACHINE_A,),
        last_attempt_number=1,
        fencing_epoch=1,
    )
    with proj_store.locks.shared(proj_store.locks.schema_key(), create=False):
        with proj_store.locks.exclusive(proj_store.locks.task_key(tid)):
            task_store.write_tombstone(tomb)
    if layout.tasks_dir.exists():
        import shutil

        shutil.rmtree(layout.tasks_dir)

    tx_ok = kernel.TxId("tx-tomb-rev3")
    tx_hi = kernel.TxId("tx-tomb-rev4")
    _register_pending(proj_store, scope, tx_ok, subject_id=tid.value, min_source_rev=3)
    _register_pending(proj_store, scope, tx_hi, subject_id=tid.value, min_source_rev=4)

    cur: ReadyRebuildCursor | None = None
    final_res = None
    for _ in range(30):
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=4, operations_limit=64),
            cursor=cur,
            updated_at=_UTC,
        )
        if res.status == "complete":
            final_res = res
            break
        assert res.status == "incomplete" and res.cursor is not None
        cur = res.cursor
    assert final_res is not None and final_res.status == "complete"
    fence = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None
    assert tx_ok.value not in fence.pending
    assert tx_hi.value in fence.pending


def test_rebuild_owner_step_emit_slice_pending_no_duplicate_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N05 W3-A: budget hit writing bp_*.json sets emit_slice_pending and resumes without re-appending page."""
    from qqtools.plugins.qexp.projections.ready import index as ri_mod

    _layout, _store, proj_store, task_store, ptx, ready_index = _setup_env(tmp_path)
    scope = kernel.ScopeKey("ready:standalone")
    _init_scope_fence(proj_store, scope, tx_id="tx-slice-init")
    _put_task(task_store, ptx, _task_id(1), group_name=None, machines=(_MACHINE_A, _MACHINE_B), queue_rank=1)

    orig_write = ri_mod._write_candidate_json
    failed_once = False

    def _fail_first_bp(cow, rel_path, payload, *, budget, max_bytes=ri_mod._REBUILD_PLAN_MAX_BYTES):
        nonlocal failed_once
        if "/plan/bp_" in rel_path and not failed_once:
            failed_once = True
            return False
        return orig_write(cow, rel_path, payload, budget=budget, max_bytes=max_bytes)

    monkeypatch.setattr(ri_mod, "_write_candidate_json", _fail_first_bp)

    cur = None
    saw_pending = False
    final_res = None
    for _ in range(30):
        res = ready_index.rebuild_owner_step(
            scope,
            actor=_actor(),
            budget=_fresh_budget(items_limit=8, operations_limit=64),
            cursor=cur,
            updated_at=_UTC,
        )
        if res.status == "complete":
            final_res = res
            break
        assert res.status == "incomplete" and res.cursor is not None
        cur = res.cursor
        if cur.emit_slice_pending:
            saw_pending = True

    assert failed_once is True
    assert saw_pending is True
    assert final_res is not None and final_res.status == "complete"
    manifest = ready_index.read_owner_manifest(scope)
    assert manifest is not None
    assert sum(m.entry_count for m in manifest.buckets.values()) == 1
