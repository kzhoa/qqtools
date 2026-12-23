"""Integration tests for Format-7 Observation View '5' floors, capacity gate, rebuild resurrection guard, manifest version rejection, and semantic audit."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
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
    COW_MANIFEST_MAX_BYTES,
    CoverageState,
    CoverageVerifier,
    CowPageStore,
    MonotonicDelta,
    ProjectionReasonCode,
    ProjectionUnavailableError,
)
from qqtools.plugins.qexp.projections.observation import (
    OBSERVATION_LAYOUT_VERSION,
    ObservationIndex,
    ObservationQueryStore,
    ObservationRow,
    observation_shard_hex,
)
from qqtools.plugins.qexp.projections.runner.handlers_lifecycle import _collect_live_cow_paths, _SealedOnlyApplier

_UTC = datetime(2026, 12, 23, 0, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-23T00:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-obs-layout")
_MACHINE_A = kernel.MachineName("gpu-01")
_GROUP_A = kernel.GroupName("train-a")
_RUNTIME_ID = kernel.RuntimeId("d" * 64)


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_MACHINE_A,
        capabilities=caps,
        runtime_id=_RUNTIME_ID if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-obs-1") if needs_claim else None,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _find_in_shard(shard_hex: str, count: int, *, start_seed: int = 1) -> list[kernel.TaskId]:
    out: list[kernel.TaskId] = []
    seed = start_seed
    while len(out) < count:
        tid = _tid(seed)
        if observation_shard_hex(tid) == shard_hex:
            out.append(tid)
        seed += 1
    return sorted(out, key=lambda t: t.value)


def _setup(tmp_path: Path):
    store = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    proj = project.ProjectStore(root, storage=store, require_class_a_for_multiwriter=False)
    proj.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = proj.layout
    locks = proj.locks
    task_store = TaskCellStore(layout, storage=store, locks=locks)
    ptx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=locks),
        require_class_a_for_multiwriter=False,
    )
    verifier = CoverageVerifier(
        layout, project_id=_PROJECT_ID, reader=proj.reader, storage=store, locks=locks.hierarchy
    )
    obs = ObservationIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        reader=proj.reader,
        project_store=proj,
        verifier=verifier,
    )
    qstore = ObservationQueryStore(obs, verifier=verifier, reader=proj.reader, storage=store, locks=locks)
    for i in range(16):
        obs.bootstrap_shard_if_missing(f"{i:02x}", actor=_actor(), updated_at=_UTC)
    return layout, store, proj, task_store, ptx, obs, qstore


def _make_row(
    tid: kernel.TaskId,
    *,
    rev: int = 1,
    phase: str = "queued",
    group_name: str | None = _GROUP_A.value,
    name: str | None = None,
) -> ObservationRow:
    return ObservationRow(
        task_id=tid.value,
        source_task_rev=rev,
        tombstone_bit=0,
        submission_op_id=None,
        name=name or f"task-{tid.value[-4:]}",
        group_name=group_name,
        phase=phase,
        paused=False,
        phase_changed_at=_UTC_STR,
        lane="gpu",
        requested_gpus=1,
        requested_cpus=None,
        queue_rank=10 if phase == "queued" else None,
        claim_machine=None,
        current_attempt_id=None,
        created_at=_UTC_STR,
    )


def _register_pending(
    proj: project.ProjectStore,
    scope: kernel.ScopeKey,
    tx_id: kernel.TxId,
    subject_id: str,
    *,
    entity_kind: project.ScopeEntityKind = "task",
    min_source_rev: int = 1,
    op_kind: str = "upsert",
    permanent_delete: bool = False,
) -> None:
    proj.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=scope,
                    entity_kind=entity_kind,
                    subject_id=subject_id,
                    min_source_rev=min_source_rev,
                    op_kind=op_kind,
                    permanent_delete=permanent_delete,
                ),
            ),
            tx_id=tx_id,
            updated_at=_UTC,
        ),
        actor=_actor(),
    )


def _put_task(
    task_store: TaskCellStore,
    ptx: ProjectTx,
    tid: kernel.TaskId,
    *,
    phase: str = "queued",
    name: str | None = None,
) -> TaskAggregate:
    agg = TaskAggregate(
        task_id=tid,
        name=name or f"t-{tid.value[-4:]}",
        group_name=_GROUP_A,
        phase=phase,  # type: ignore[arg-type]
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=kernel.Digest(storage.canonical_json_digest({"tid": tid.value})),
            inline_spec={"cmd": ["echo", tid.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE_A),
        scheduling=TaskSchedulingState(ready_generation=1, queue_rank=10, paused=False),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        tid,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"seed-{tid.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_actor(kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def test_view5_scales_past_1400_floors_sealed_applier_gc_and_capacity_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _layout, _store, proj, _ts, _ptx, obs, _qstore = _setup(tmp_path)
    actor = _actor()
    hx = "03"
    scope = kernel.ScopeKey(f"obs:{hx}")
    tids = _find_in_shard(hx, 1500)

    # Register 1 stalled intent so deletion floors stay active across 1,500 deletions.
    stalled_tx = kernel.TxId("tx-stalled-floor-scale")
    _register_pending(proj, scope, stalled_tx, tids[0].value, min_source_rev=1)

    del_tx = kernel.TxId("tx-del-1500")
    _register_pending(proj, scope, del_tx, tids[0].value, min_source_rev=5, op_kind="delete", permanent_delete=True)
    deltas = tuple(MonotonicDelta(del_tx, t.value, (5, 1), "delete", 1) for t in tids)
    assert obs.apply_task_deltas(scope, del_tx, deltas, actor=actor) == "published"

    manifest = obs.read_shard_manifest(hx)
    assert manifest is not None
    assert manifest["obs_layout_version"] == OBSERVATION_LAYOUT_VERSION == 1
    assert manifest["view_counts"]["5"] == 1500
    assert len(storage.canonical_json_bytes(manifest)) <= COW_MANIFEST_MAX_BYTES

    # Verify View "5" floors live in CoW pages and block stale resurrection.
    floors = obs.read_shard_deletion_floors(hx)
    assert len(floors) == 1500
    assert floors[tids[100].value].sort_key == (5, 1)

    # _SealedOnlyApplier detects View "5" floors via view_counts["5"] > 0.
    sealed = _SealedOnlyApplier()
    sealed.apply_to_leaf(manifest, (), clear_all_floors=True)
    assert sealed.floors_need_clear is True

    # _collect_live_cow_paths keeps all View "5" CoW pages alive during GC.
    fence = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None and fence.view_root is not None
    cow = obs.cow_store_for_shard(hx)
    live_paths = _collect_live_cow_paths(cow, "observation", fence.view_root, fence.view_root_digest)
    v5_refs = list(cow.iter_page_refs_in_range(manifest, min_key=("5",), max_key=("5", "\U0010ffff")))
    assert len(v5_refs) >= 2
    assert all(r.page_path in live_paths for r in v5_refs)

    # RecordSizeError("cow_manifest") -> PROJECTION_CAPACITY_EXCEEDED leaving prior manifest/fence intact.
    prev_fence = proj.reader.read_scope_fence(scope, ensure_durable=True)
    cap_tx = kernel.TxId("tx-cap-overflow")
    _register_pending(proj, scope, cap_tx, tids[0].value, min_source_rev=6)
    orig_write_manifest = CowPageStore.write_manifest

    def _boom_manifest(self, *args, **kwargs):
        raise storage.RecordSizeError("cow_manifest", 70_000, COW_MANIFEST_MAX_BYTES)

    monkeypatch.setattr(CowPageStore, "write_manifest", _boom_manifest)
    with pytest.raises(ProjectionUnavailableError) as cap_exc:
        obs.apply_task_deltas(
            scope,
            cap_tx,
            (MonotonicDelta(cap_tx, tids[0].value, (6,), "upsert", 0, _make_row(tids[0], rev=6).to_dict()),),
            actor=actor,
        )
    assert cap_exc.value.reason == ProjectionReasonCode.PROJECTION_CAPACITY_EXCEEDED.to_ref()
    after_fail_fence = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert after_fail_fence is not None and prev_fence is not None
    assert after_fail_fence.view_root == prev_fence.view_root
    monkeypatch.setattr(CowPageStore, "write_manifest", orig_write_manifest)

    # Clear cap_tx (stale floor check) then clear stalled_tx -> O(1) View "5" bulk clear with 0 View "5" page reads!
    assert (
        obs.apply_task_deltas(
            scope,
            cap_tx,
            (MonotonicDelta(cap_tx, tids[0].value, (4,), "upsert", 0, _make_row(tids[0], rev=4).to_dict()),),
            actor=actor,
        )
        == "noop_monotonic"
    )
    read_v5_paths: list[str] = []
    orig_read_page = CowPageStore.read_page

    def _spy_read_page(self, page_rel_path: str, *args, **kwargs):
        if "/v5." in page_rel_path:
            read_v5_paths.append(page_rel_path)
        return orig_read_page(self, page_rel_path, *args, **kwargs)

    monkeypatch.setattr(CowPageStore, "read_page", _spy_read_page)
    assert obs.apply_task_deltas(scope, stalled_tx, (), actor=actor) == "published"
    assert read_v5_paths == []  # 0 View "5" page reads on clear_all_floors!
    cleared_manifest = obs.read_shard_manifest(hx)
    assert cleared_manifest is not None
    assert cleared_manifest["view_counts"]["5"] == 0
    assert obs.read_shard_deletion_floors(hx) == {}


def test_rebuild_tombstone_clearance_targeted_pruning_and_gather_floor_preservation(tmp_path: Path) -> None:
    layout, _store, proj, task_store, ptx, obs, _qstore = _setup(tmp_path)
    actor = _actor()
    hx = "07"
    scope = kernel.ScopeKey(f"obs:{hx}")
    t1, t2, t3 = _find_in_shard(hx, 3)

    # Part A: Tombstone-aware clearance after tasks/T1/ removal + targeted pruning of unrelated floor T2.
    t1_agg = _put_task(task_store, ptx, t1, phase="succeeded", name="cleaned-t1")
    assert t1_agg.rev is not None
    task_store.write_tombstone(
        TaskTombstone(
            task_id=t1,
            cleanup_obligation_id=kernel.OperationId("op-clean-t1"),
            cleaned_at=_UTC_STR,
            cleaned_by_machine=_MACHINE_A,
            final_task_rev=t1_agg.rev,
            required_machines=(_MACHINE_A,),
            last_attempt_number=0,
            fencing_epoch=0,
        )
    )
    # Remove tasks/<t1>/ directory to simulate post-cleanup state (only tombstone remains!).
    shutil.rmtree(layout.task_dir(t1))

    # Plant floors for T2 (unrelated historical) and T3 (still-pending), plus pending upsert tx_old for T1.
    tx_old = kernel.TxId("tx-old-t1-upsert")
    tx_t3_pending = kernel.TxId("tx-pending-t3")
    tx_seed_floors = kernel.TxId("tx-seed-floors")
    _register_pending(proj, scope, tx_old, t1.value, min_source_rev=1)
    _register_pending(proj, scope, tx_t3_pending, t3.value, min_source_rev=4)
    _register_pending(proj, scope, tx_seed_floors, t2.value, min_source_rev=3, op_kind="delete", permanent_delete=True)
    assert (
        obs.apply_task_deltas(
            scope,
            tx_seed_floors,
            (
                MonotonicDelta(tx_seed_floors, t2.value, (3, 1), "delete", 1),
                MonotonicDelta(tx_seed_floors, t3.value, (4, 1), "delete", 1),
            ),
            actor=actor,
        )
        == "published"
    )
    assert set(obs.read_shard_deletion_floors(hx)) == {t2.value, t3.value}

    # Rebuild: tx_old MUST be cleared via tombstone, T2 pruned, T3 retained.
    obs.rebuild_shard(hx, actor=actor, updated_at=_UTC)
    floors_after = obs.read_shard_deletion_floors(hx)
    assert t2.value not in floors_after
    assert t3.value in floors_after and floors_after[t3.value].sort_key == (4, 1)

    # Delayed replay of tx_old (expected_incarnation=None) MUST NOT resurrect T1!
    replay_t1 = obs.apply_task_deltas(
        scope,
        tx_old,
        (MonotonicDelta(tx_old, t1.value, (1,), "upsert", 0, _make_row(t1, rev=1).to_dict()),),
        actor=actor,
    )
    assert replay_t1 == "already_reconciled"
    assert all(r.task_id != t1.value for r in obs.read_shard_rows(hx))

    # Clear tx_t3_pending so shard 07 returns clean before Part B.
    assert obs.apply_task_deltas(scope, tx_t3_pending, (), actor=actor) == "published"

    # Part B: Format-7 View "5" floor + pending entity_kind="gather" rebuild preservation.
    hx2 = "08"
    scope2 = kernel.ScopeKey(f"obs:{hx2}")
    t_g_id = _find_in_shard(hx2, 1)[0]
    tx_gather = kernel.TxId("tx-pending-gather")
    _register_pending(
        proj,
        scope2,
        tx_gather,
        _MACHINE_A.value,
        entity_kind="gather",
        min_source_rev=1,
        op_kind="gather_batch",
    )
    tx_del_g = kernel.TxId("tx-del-gather-target")
    _register_pending(proj, scope2, tx_del_g, t_g_id.value, min_source_rev=7, op_kind="delete", permanent_delete=True)
    assert (
        obs.apply_task_deltas(
            scope2,
            tx_del_g,
            (MonotonicDelta(tx_del_g, t_g_id.value, (7, 1), "delete", 1),),
            actor=actor,
        )
        == "published"
    )
    pre_m = obs.read_shard_manifest(hx2)
    assert pre_m is not None
    assert pre_m["obs_layout_version"] == 1
    assert pre_m["view_counts"]["5"] == 1
    assert obs.read_shard_deletion_floors(hx2)[t_g_id.value].sort_key == (7, 1)

    # Rebuild preserves View "5" floor while the coalesced gather intent remains pending!
    obs.rebuild_shard(hx2, actor=actor, updated_at=_UTC)
    rebuilt_m = obs.read_shard_manifest(hx2)
    assert rebuilt_m is not None
    assert rebuilt_m["obs_layout_version"] == 1
    assert rebuilt_m["view_counts"]["5"] == 1
    assert obs.read_shard_deletion_floors(hx2)[t_g_id.value].sort_key == (7, 1)

    # Delayed gather replay for t_g_id (rev=5 < floor (7,1)) MUST NOT resurrect t_g_id!
    gather_outcome = obs.apply_task_deltas(
        scope2,
        tx_gather,
        (MonotonicDelta(tx_gather, t_g_id.value, (5,), "upsert", 0, _make_row(t_g_id, rev=5).to_dict()),),
        actor=actor,
    )
    # Last pending intent clears View "5" floors while suppressing the stale upsert -> published with 0 live rows!
    assert gather_outcome == "published"
    assert obs.read_shard_rows(hx2) == ()
    assert obs.read_shard_deletion_floors(hx2) == {}


def test_semantic_health_audit_catches_valid_digest_secondary_divergence(tmp_path: Path) -> None:
    _layout, _store, proj, _ts, _ptx, obs, _qstore = _setup(tmp_path)
    actor = _actor()
    hx = "09"
    scope = kernel.ScopeKey(f"obs:{hx}")
    t1 = _find_in_shard(hx, 1)[0]

    tx1 = kernel.TxId("tx-sem-1")
    _register_pending(proj, scope, tx1, t1.value, min_source_rev=1)
    assert (
        obs.apply_task_deltas(
            scope,
            tx1,
            (MonotonicDelta(tx1, t1.value, (1,), "upsert", 0, _make_row(t1, rev=1, phase="queued").to_dict()),),
            actor=actor,
        )
        == "published"
    )
    assert obs.check_health_readonly(hx)[0].healthy is True

    # Rewrite View "1" page with valid CoW digest and SAME entry_count=1, but stale phase="running" vs View "0" "queued".
    cow = obs.cow_store_for_shard(hx)
    fence = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None and fence.view_root is not None
    m = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
    refs = list(cow.iter_manifest_page_refs(m))
    new_refs = []
    for ref in refs:
        if ref.min_key[0] == "1":
            bad_entry = {
                "group_name": _GROUP_A.value,
                "task_id": t1.value,
                "phase": "running",  # diverges from primary View "0" ("queued")!
                "paused": False,
                "lane": "gpu",
                "phase_changed_at": _UTC_STR,
            }
            new_refs.append(
                cow.write_page(
                    incarnation=str(m["incarnation"]),
                    page_rev=int(m["rev"]) + 1,
                    page_index=0,
                    entries=[bad_entry],
                    min_key=ref.min_key,
                    max_key=ref.max_key,
                    rel_path=f"pages/v1.p0000.r{int(m['rev']) + 1:010d}.corrupt1.json",
                )
            )
        else:
            new_refs.append(ref)
    bad_rel, bad_dig = cow.write_manifest(
        incarnation=str(m["incarnation"]),
        rev=int(m["rev"]) + 1,
        page_refs=new_refs,
        extra_fields={
            "obs_layout_version": OBSERVATION_LAYOUT_VERSION,
            "entry_count": m["entry_count"],
            "phase_counts": m["phase_counts"],
            "paused_queued_count": m["paused_queued_count"],
            "view_counts": m["view_counts"],
        },
    )
    locks = proj.locks
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.scope_key(scope)):
        proj.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=scope,
                expected_rev=kernel.ExpectedRevision(fence.rev),
                tx_id=kernel.TxId("tx-sem-corrupt"),
                covered_rev=fence.rev.value + 1,
                view_root=bad_rel,
                view_root_digest=bad_dig,
                scope_incarnation=fence.scope_incarnation,
                updated_at=_UTC,
            ),
            actor=actor,
        )

    health = obs.check_health_readonly(hx)[0]
    assert health.healthy is False
    assert health.coverage.verdict is kernel.ProofVerdict.CORRUPT
    assert health.coverage.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()


def test_rebuild_aborts_fail_closed_on_view5_eio_and_prevents_resurrection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EIO reading View '5' floor page with pending gather intent must abort rebuild without mutating fence."""
    import errno

    layout, _store, proj, task_store, ptx, obs, _qstore = _setup(tmp_path)
    actor = _actor()
    hx = "0a"
    scope = kernel.ScopeKey(f"obs:{hx}")
    t_cleaned, t_floor_only = _find_in_shard(hx, 2)

    # Create and tombstone t_cleaned, then remove its tasks/<tid>/ directory (post-cleanup durable tombstone).
    t_agg = _put_task(task_store, ptx, t_cleaned, phase="succeeded", name="cleaned-eio")
    assert t_agg.rev is not None
    task_store.write_tombstone(
        TaskTombstone(
            task_id=t_cleaned,
            cleanup_obligation_id=kernel.OperationId("op-clean-eio"),
            cleaned_at=_UTC_STR,
            cleaned_by_machine=_MACHINE_A,
            final_task_rev=t_agg.rev,
            required_machines=(_MACHINE_A,),
            last_attempt_number=0,
            fencing_epoch=0,
        )
    )
    shutil.rmtree(layout.task_dir(t_cleaned))

    # Plant View "5" floors for both t_cleaned and t_floor_only alongside a pending gather intent.
    tx_gather = kernel.TxId("tx-gather-eio-guard")
    _register_pending(
        proj,
        scope,
        tx_gather,
        _MACHINE_A.value,
        entity_kind="gather",
        min_source_rev=1,
        op_kind="gather_batch",
    )
    tx_del = kernel.TxId("tx-del-eio-guard")
    _register_pending(
        proj, scope, tx_del, t_floor_only.value, min_source_rev=5, op_kind="delete", permanent_delete=True
    )
    assert (
        obs.apply_task_deltas(
            scope,
            tx_del,
            (
                MonotonicDelta(tx_del, t_cleaned.value, (t_agg.rev.value, 1), "delete", 1),
                MonotonicDelta(tx_del, t_floor_only.value, (5, 1), "delete", 1),
            ),
            actor=actor,
        )
        == "published"
    )
    fence_before = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_before is not None and fence_before.view_root is not None
    assert set(obs.read_shard_deletion_floors(hx)) == {t_cleaned.value, t_floor_only.value}

    # Inject EIO when reading any View "5" floor page during rebuild_shard.
    orig_read_bytes = storage.DurableStore.read_bytes_limited

    def _eio_on_v5(self, path: Path, *args, **kwargs):
        if "/v5." in str(path):
            raise OSError(errno.EIO, "simulated EIO on View '5' floor page")
        return orig_read_bytes(self, path, *args, **kwargs)

    monkeypatch.setattr(storage.DurableStore, "read_bytes_limited", _eio_on_v5)
    with pytest.raises((ProjectionUnavailableError, OSError)):
        obs.rebuild_shard(hx, actor=actor, updated_at=_UTC)
    monkeypatch.setattr(storage.DurableStore, "read_bytes_limited", orig_read_bytes)

    # Original fence revision, view_root, and View "5" floors MUST survive untouched!
    fence_after = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_after is not None
    assert fence_after.rev == fence_before.rev
    assert fence_after.view_root == fence_before.view_root
    assert fence_after.view_root_digest == fence_before.view_root_digest
    assert set(obs.read_shard_deletion_floors(hx)) == {t_cleaned.value, t_floor_only.value}

    # Delayed gather replay MUST NOT resurrect either cleaned task!
    outcome = obs.apply_task_deltas(
        scope,
        tx_gather,
        (
            MonotonicDelta(tx_gather, t_cleaned.value, (1,), "upsert", 0, _make_row(t_cleaned, rev=1).to_dict()),
            MonotonicDelta(tx_gather, t_floor_only.value, (3,), "upsert", 0, _make_row(t_floor_only, rev=3).to_dict()),
        ),
        actor=actor,
    )
    assert outcome == "published"
    assert obs.read_shard_rows(hx) == ()
    assert obs.read_shard_deletion_floors(hx) == {}


@pytest.mark.parametrize("tamper_mode", ["null_version", "missing_version", "wrong_version"])
def test_rebuild_rejects_manifest_with_invalid_or_missing_version_preserving_floors(
    tmp_path: Path, tamper_mode: str
) -> None:
    """Manifests with null, omitted, or unsupported obs_layout_version fail closed on read, write, and rebuild."""
    _layout, _store, proj, _task_store, _ptx, obs, _qstore = _setup(tmp_path)
    actor = _actor()
    hx = "0b"
    scope = kernel.ScopeKey(f"obs:{hx}")
    (t_cleaned,) = _find_in_shard(hx, 1)

    tx_gather = kernel.TxId("tx-gather-corrupt-ver")
    _register_pending(
        proj,
        scope,
        tx_gather,
        _MACHINE_A.value,
        entity_kind="gather",
        min_source_rev=1,
        op_kind="gather_batch",
    )
    tx_del = kernel.TxId("tx-del-corrupt-ver")
    _register_pending(proj, scope, tx_del, t_cleaned.value, min_source_rev=5, op_kind="delete", permanent_delete=True)
    assert (
        obs.apply_task_deltas(
            scope,
            tx_del,
            (MonotonicDelta(tx_del, t_cleaned.value, (5, 1), "delete", 1),),
            actor=actor,
        )
        == "published"
    )
    fence_valid = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_valid is not None and fence_valid.view_root is not None

    cow = obs.cow_store_for_shard(hx)
    valid_manifest = cow.read_manifest(fence_valid.view_root, expected_digest=fence_valid.view_root_digest)

    def _tampered_extras(src: Mapping[str, Any]) -> dict[str, Any]:
        extras = {
            key: src[key]
            for key in ("obs_layout_version", "entry_count", "phase_counts", "paused_queued_count", "view_counts")
            if key in src
        }
        if tamper_mode == "null_version":
            extras["obs_layout_version"] = None
        elif tamper_mode == "missing_version":
            extras.pop("obs_layout_version", None)
        else:
            extras["obs_layout_version"] = 2
        return extras

    tampered_rel, tampered_digest = cow.write_manifest(
        incarnation=fence_valid.scope_incarnation.value,
        rev=fence_valid.rev.value + 1,
        page_refs=cow.iter_manifest_page_refs(valid_manifest),
        extra_fields=_tampered_extras(valid_manifest),
        rel_path=f"manifests/tampered-{tamper_mode}.json",
    )

    locks = proj.locks
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.scope_key(scope)):
        proj.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=scope,
                expected_rev=kernel.ExpectedRevision(fence_valid.rev),
                tx_id=kernel.TxId(f"tx-tamper-{tamper_mode}"),
                covered_rev=fence_valid.rev.value + 1,
                view_root=tampered_rel,
                view_root_digest=tampered_digest,
                scope_incarnation=fence_valid.scope_incarnation,
                updated_at=_UTC,
            ),
            actor=actor,
        )
    fence_before = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_before is not None and fence_before.view_root == tampered_rel

    # Direct reads, incremental writes, and rebuild all pass CoW file-digest verification and fail closed
    # inside validate_observation_manifest_meta (corrupt_observation_manifest) without mutating the fence.
    with pytest.raises(ProjectionUnavailableError) as read_exc:
        obs.read_shard_rows(
            hx,
            view_root=tampered_rel,
            view_root_digest=tampered_digest,
        )
    assert read_exc.value.code == "corrupt_observation_manifest"
    assert read_exc.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    with pytest.raises(ProjectionUnavailableError) as write_exc:
        obs.apply_task_deltas(
            scope,
            tx_gather,
            (MonotonicDelta(tx_gather, t_cleaned.value, (5,), "upsert", 0, _make_row(t_cleaned, rev=5).to_dict()),),
            actor=actor,
        )
    assert write_exc.value.code == "corrupt_observation_manifest"
    assert write_exc.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    with pytest.raises(ProjectionUnavailableError) as rebuild_exc:
        obs.rebuild_shard(hx, actor=actor, updated_at=_UTC)
    assert rebuild_exc.value.code == "corrupt_observation_manifest"
    assert rebuild_exc.value.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()

    fence_after = proj.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_after is not None
    assert fence_after.rev == fence_before.rev
    assert fence_after.view_root == fence_before.view_root
    assert fence_after.view_root_digest == fence_before.view_root_digest

    # On a clean (pending_empty) shard, read-only health audit also rejects the tampered manifest as CORRUPT.
    hx_clean = "0c"
    scope_clean = kernel.ScopeKey(f"obs:{hx_clean}")
    fence_clean = proj.reader.read_scope_fence(scope_clean, ensure_durable=True)
    assert fence_clean is not None and fence_clean.view_root is not None
    cow_clean = obs.cow_store_for_shard(hx_clean)
    valid_clean = cow_clean.read_manifest(fence_clean.view_root, expected_digest=fence_clean.view_root_digest)
    clean_rel, clean_digest = cow_clean.write_manifest(
        incarnation=fence_clean.scope_incarnation.value,
        rev=fence_clean.rev.value + 1,
        page_refs=cow_clean.iter_manifest_page_refs(valid_clean),
        extra_fields=_tampered_extras(valid_clean),
        rel_path=f"manifests/tampered-clean-{tamper_mode}.json",
    )
    with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.scope_key(scope_clean)):
        proj.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=scope_clean,
                expected_rev=kernel.ExpectedRevision(fence_clean.rev),
                tx_id=kernel.TxId(f"tx-tamper-clean-{tamper_mode}"),
                covered_rev=fence_clean.rev.value + 1,
                view_root=clean_rel,
                view_root_digest=clean_digest,
                scope_incarnation=fence_clean.scope_incarnation,
                updated_at=_UTC,
            ),
            actor=actor,
        )
    health_clean = obs.check_health_readonly(hx_clean)[0]
    assert health_clean.healthy is False
    assert health_clean.coverage.state is CoverageState.UNVERIFIED
    assert health_clean.coverage.verdict is kernel.ProofVerdict.CORRUPT
    assert health_clean.coverage.reason == ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
    with pytest.raises(ProjectionUnavailableError) as clean_read_exc:
        obs.read_shard_rows(hx_clean, view_root=clean_rel, view_root_digest=clean_digest)
    assert clean_read_exc.value.code == "corrupt_observation_manifest"
