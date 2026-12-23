"""Integration tests for ``qexp.projections.observation``."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.layout import OBSERVATION_SHARD_COUNT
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
    CoverageState,
    CoverageVerifier,
    MonotonicDelta,
    default_leaf_base_dir,
)
from qqtools.plugins.qexp.projections.observation import (
    OBSERVATION_LAYOUT_VERSION,
    OBSERVATION_PAGE_MAX_BYTES,
    OBSERVATION_PAGE_MAX_ENTRIES,
    ObservationIndex,
    ObservationRow,
    observation_shard_hex,
    observation_shard_scope_key,
)

_UTC = datetime(2026, 12, 21, 18, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T18:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-obs-idx")
_MACHINE_A = kernel.MachineName("gpu-01")
_GROUP_A = kernel.GroupName("train-a")
_GROUP_B = kernel.GroupName("eval-b")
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
    ObservationIndex,
    CoverageVerifier,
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
    obs_index = ObservationIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        project_store=proj_store,
    )
    verifier = CoverageVerifier(
        layout,
        project_id=_PROJECT_ID,
        reader=proj_store.reader,
        storage=store,
        locks=locks.hierarchy,
    )
    return layout, store, proj_store, task_store, ptx, obs_index, verifier


def _make_row(
    task_id: kernel.TaskId,
    *,
    rev: int = 1,
    tombstone_bit: int = 0,
    phase: str = "queued",
    paused: bool = False,
    group_name: str | None = None,
    name: str | None = None,
    lane: str = "gpu",
    queue_rank: int | None = 10,
    submission_op_id: str | None = None,
) -> ObservationRow:
    return ObservationRow(
        task_id=task_id.value,
        source_task_rev=rev,
        tombstone_bit=1 if tombstone_bit else 0,
        submission_op_id=submission_op_id,
        name=name if name is not None else f"task-{task_id.value}",
        group_name=group_name,
        phase=phase,
        paused=paused,
        phase_changed_at=_UTC_STR,
        lane="cpu" if lane == "cpu" else "gpu",
        requested_gpus=0 if lane == "cpu" else 1,
        requested_cpus=4 if lane == "cpu" else None,
        queue_rank=queue_rank,
        claim_machine=_MACHINE_A.value if phase == "running" else None,
        current_attempt_id=None,
        created_at=_UTC_STR,
    )


def _register_pending_task_tx(
    proj_store: project.ProjectStore,
    scope: kernel.ScopeKey,
    tx_id: kernel.TxId,
    task_id: kernel.TaskId,
    *,
    min_source_rev: int = 1,
    op_kind: str = "upsert",
    permanent_delete: bool = False,
) -> None:
    touch = project.ScopeTouch(
        scope_key=scope,
        entity_kind="task",
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=task_id.value,
        min_source_rev=min_source_rev,
        op_kind="delete" if op_kind == "delete" else "upsert",
        permanent_delete=permanent_delete,
    )
    proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(touches=(touch,), tx_id=tx_id, updated_at=_UTC),
        actor=_actor(),
    )


def _put_task(
    task_store: TaskCellStore,
    project_tx: ProjectTx,
    task_id: kernel.TaskId,
    *,
    group_name: kernel.GroupName | None = None,
    phase: str = "queued",
    paused: bool = False,
    name: str | None = None,
    lane: kernel.Lane = kernel.Lane.GPU,
) -> TaskAggregate:
    if group_name is not None:
        placement = kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
    else:
        placement = kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,))
    agg = TaskAggregate(
        task_id=task_id,
        name=name if name is not None else f"t-{task_id.value}",
        group_name=group_name,
        phase=phase,  # type: ignore[arg-type]
        placement=placement,
        spec_ref=TaskSpecRef(
            lane=lane,
            requested_gpus=0 if lane is kernel.Lane.CPU else 1,
            requested_cpus=2 if lane is kernel.Lane.CPU else None,
            working_directory="/tmp/work",
            spec_digest=_digest(task_id.value),
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE_A),
        scheduling=TaskSchedulingState(
            ready_generation=1,
            queue_rank=10,
            paused=paused,
            paused_at=_UTC_STR if paused else None,
        ),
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


def _find_task_ids_in_same_shard(target_shard: str, count: int, *, start_seed: int = 1) -> list[kernel.TaskId]:
    found: list[kernel.TaskId] = []
    seed = start_seed
    while len(found) < count:
        tid = _task_id(seed)
        seed += 1
        if observation_shard_hex(tid) == target_shard:
            found.append(tid)
    found.sort()
    return found


def test_shard_determinism_and_layout_constants() -> None:
    seen_shards: set[str] = set()
    for seed in range(1, 200):
        tid = _task_id(seed)
        hx = observation_shard_hex(tid)
        expected = f"{kernel.stable_shard_index(tid.value, OBSERVATION_SHARD_COUNT):02x}"
        assert hx == expected
        assert observation_shard_scope_key(tid) == kernel.ScopeKey(f"obs:{hx}")
        seen_shards.add(hx)
    assert len(seen_shards) == OBSERVATION_SHARD_COUNT
    assert OBSERVATION_LAYOUT_VERSION == 1
    assert OBSERVATION_PAGE_MAX_ENTRIES == 256
    assert OBSERVATION_PAGE_MAX_BYTES == 49_152


def test_observation_index_upserts_tombstones_monotonicity_and_rebuild(tmp_path: Path) -> None:
    _layout, _store, proj_store, task_store, ptx, obs_index, _verifier = _setup_env(tmp_path)
    actor = _actor()

    shard_hex = "0a"
    t1, t2, t3 = _find_task_ids_in_same_shard(shard_hex, 3)
    scope = observation_shard_scope_key(t1)
    assert scope == kernel.ScopeKey(f"obs:{shard_hex}")

    # Register two concurrent pending txs so deletion_floors survive until pending_empty.
    tx1 = kernel.TxId("tx-batch-1")
    tx2 = kernel.TxId("tx-stale-2")
    _register_pending_task_tx(proj_store, scope, tx1, t1, min_source_rev=6)
    _register_pending_task_tx(proj_store, scope, tx2, t1, min_source_rev=5)

    row_t1_v6 = _make_row(t1, rev=6, phase="queued", paused=True, group_name=_GROUP_A.value, name="alpha")
    row_t2_v2 = _make_row(t2, rev=2, phase="running", paused=False, group_name=_GROUP_A.value, name="beta")
    row_t3_v1 = _make_row(t3, rev=1, phase="queued", paused=False, group_name=_GROUP_B.value, name="gamma", lane="cpu")

    outcome1 = obs_index.apply_task_deltas(
        scope,
        tx1,
        (
            MonotonicDelta(tx1, t1.value, (6,), "upsert", 0, row_t1_v6.to_dict()),
            MonotonicDelta(tx1, t2.value, (2,), "upsert", 0, row_t2_v2.to_dict()),
            MonotonicDelta(tx1, t3.value, (1,), "upsert", 0, row_t3_v1.to_dict()),
        ),
        actor=actor,
    )
    assert outcome1 == "published"

    summary = obs_index.read_shard_summary(shard_hex)
    assert summary is not None
    assert dict(summary.phase_counts) == {"queued": 2, "running": 1}
    assert summary.paused_queued_count == 1
    assert summary.entry_count == 3

    # Out-of-order older upsert (rev=5) must be suppressed by live rev=6.
    row_t1_v5 = _make_row(t1, rev=5, phase="failed", paused=False, group_name=_GROUP_A.value, name="stale")
    outcome2 = obs_index.apply_task_deltas(
        scope,
        tx2,
        (MonotonicDelta(tx2, t1.value, (5,), "upsert", 0, row_t1_v5.to_dict()),),
        actor=actor,
    )
    assert outcome2 == "noop_monotonic"
    rows = obs_index.read_shard_rows(shard_hex)
    assert [r.task_id for r in rows] == sorted((t1.value, t2.value, t3.value))
    assert next(r for r in rows if r.task_id == t1.value).phase == "queued"

    # Tombstone (6, 1) suppresses (6, 0) and (5, 0); deletion_floors retained while pending non-empty.
    tx3 = kernel.TxId("tx-del-t1")
    tx4 = kernel.TxId("tx-resurrect-t1")
    _register_pending_task_tx(proj_store, scope, tx3, t1, min_source_rev=6, op_kind="delete", permanent_delete=True)
    _register_pending_task_tx(proj_store, scope, tx4, t1, min_source_rev=6, op_kind="upsert")
    outcome3 = obs_index.apply_task_deltas(
        scope,
        tx3,
        (MonotonicDelta(tx3, t1.value, (6, 1), "delete", 1),),
        actor=actor,
    )
    assert outcome3 == "published"
    mid_manifest = obs_index.read_shard_manifest(shard_hex)
    assert mid_manifest is not None
    assert mid_manifest["obs_layout_version"] == 1
    assert mid_manifest["view_counts"]["5"] == 1
    mid_floors = obs_index.read_shard_deletion_floors(shard_hex)
    assert t1.value in mid_floors
    assert mid_floors[t1.value].to_dict() == {"rev": [6], "tombstone_bit": 1}
    assert mid_manifest["phase_counts"] == {"queued": 1, "running": 1}
    assert mid_manifest["paused_queued_count"] == 0

    # Last pending tx finishes with stale (6, 0) upsert: suppressed AND View "5" floors fully cleared!
    outcome4 = obs_index.apply_task_deltas(
        scope,
        tx4,
        (MonotonicDelta(tx4, t1.value, (6, 0), "upsert", 0, row_t1_v6.to_dict()),),
        actor=actor,
    )
    assert outcome4 == "published"
    final_manifest = obs_index.read_shard_manifest(shard_hex)
    assert final_manifest is not None
    assert final_manifest["view_counts"]["5"] == 0
    assert obs_index.read_shard_deletion_floors(shard_hex) == {}
    assert [r.task_id for r in obs_index.read_shard_rows(shard_hex)] == sorted((t2.value, t3.value))

    # Populate authoritative tasks (including one tombstoned task) and verify deterministic rebuild_shard.
    live_a = _put_task(task_store, ptx, t2, group_name=_GROUP_A, phase="queued", paused=True, name="rebuilt-a")
    live_b = _put_task(task_store, ptx, t3, group_name=_GROUP_B, phase="running", name="rebuilt-b")
    dead_c = _put_task(task_store, ptx, t1, group_name=_GROUP_A, phase="succeeded", name="dead-c")
    assert dead_c.rev is not None
    tomb = TaskTombstone(
        task_id=t1,
        cleanup_obligation_id=kernel.OperationId("op-cleanup-1"),
        cleaned_at=_UTC_STR,
        cleaned_by_machine=_MACHINE_A,
        final_task_rev=dead_c.rev,
        required_machines=(_MACHINE_A,),
        last_attempt_number=0,
        fencing_epoch=0,
    )
    task_store.write_tombstone(tomb)

    rebuild1 = obs_index.rebuild_shard(shard_hex, actor=actor, updated_at=_UTC)
    rebuild2 = obs_index.rebuild_shard(shard_hex, actor=actor, updated_at=_UTC)
    assert rebuild1.scope_incarnation != rebuild2.scope_incarnation
    assert rebuild1.view_root != rebuild2.view_root

    # Identical starting fence and identical tasks produce the exact same deterministic incarnation.
    _l2, _s2, _ps2, ts2, ptx2, obs2, _v2 = _setup_env(tmp_path / "det")
    _put_task(ts2, ptx2, t2, group_name=_GROUP_A, phase="queued", paused=True, name="rebuilt-a")
    _put_task(ts2, ptx2, t3, group_name=_GROUP_B, phase="running", name="rebuilt-b")
    _l3, _s3, _ps3, ts3, ptx3, obs3, _v3 = _setup_env(tmp_path / "det2")
    _put_task(ts3, ptx3, t2, group_name=_GROUP_A, phase="queued", paused=True, name="rebuilt-a")
    _put_task(ts3, ptx3, t3, group_name=_GROUP_B, phase="running", name="rebuilt-b")
    det1 = obs2.rebuild_shard(shard_hex, actor=actor, updated_at=_UTC)
    det2 = obs3.rebuild_shard(shard_hex, actor=actor, updated_at=_UTC)
    assert det1.scope_incarnation == det2.scope_incarnation

    rebuilt_rows = obs_index.read_shard_rows(shard_hex)
    assert [r.task_id for r in rebuilt_rows] == sorted((live_a.task_id.value, live_b.task_id.value))
    rebuilt_summary = obs_index.read_shard_summary(shard_hex)
    assert rebuilt_summary is not None
    assert dict(rebuilt_summary.phase_counts) == {"queued": 1, "running": 1}
    assert rebuilt_summary.paused_queued_count == 1

    # Read-only health check and reads work strictly under read_only_guard().
    with storage.read_only_guard("obs_readonly_test"):
        health = obs_index.check_health_readonly(shard_hex)
        assert len(health) == 1
        assert health[0].healthy is True
        assert health[0].entry_count == 2
        assert health[0].coverage.state is CoverageState.VERIFIED
        assert len(obs_index.read_shard_rows(shard_hex)) == 2
        assert obs_index.read_shard_manifest(shard_hex) is not None


def test_observation_index_leaf_base_dir_matches_default(tmp_path: Path) -> None:
    layout, _store, _proj_store, _task_store, _ptx, obs_index, _verifier = _setup_env(tmp_path)
    for idx in range(OBSERVATION_SHARD_COUNT):
        hx = f"{idx:02x}"
        scope = kernel.ScopeKey(f"obs:{hx}")
        assert obs_index.cow_store_for_shard(hx)._base_dir == default_leaf_base_dir(layout, scope)


def test_nonadjacent_updates_keep_middle_page_disjoint_and_untouched(tmp_path: Path) -> None:
    _layout, _store, proj_store, _task_store, _ptx, obs_index, _verifier = _setup_env(tmp_path)
    actor = _actor()
    shard_hex = "0c"
    tids = _find_task_ids_in_same_shard(shard_hex, OBSERVATION_PAGE_MAX_ENTRIES * 2 + 10)
    scope = observation_shard_scope_key(tids[0])

    tx_init = kernel.TxId("tx-3page-init")
    _register_pending_task_tx(proj_store, scope, tx_init, tids[0], min_source_rev=1)
    init_deltas = tuple(
        MonotonicDelta(
            tx_init, tid.value, (1,), "upsert", 0, _make_row(tid, rev=1, phase="queued", name=f"p-{idx}").to_dict()
        )
        for idx, tid in enumerate(tids)
    )
    assert obs_index.apply_task_deltas(scope, tx_init, init_deltas, actor=actor) == "published"
    m1 = obs_index.read_shard_manifest(shard_hex)
    assert m1 is not None
    refs1 = [r for r in obs_index.iter_manifest_page_refs(shard_hex, m1) if r.min_key[0] == "0"]
    assert len(refs1) >= 3
    mid_tid = kernel.TaskId(str(refs1[1].min_key[1]))
    del_tid = tids[0]
    upd_a_tid = tids[1]
    upd_c_tid = tids[-1]
    tx_nonadj = kernel.TxId("tx-nonadj-upd")
    _register_pending_task_tx(proj_store, scope, tx_nonadj, upd_a_tid, min_source_rev=2)
    deltas = (
        MonotonicDelta(tx_nonadj, del_tid.value, (2, 1), "delete", 1),
        MonotonicDelta(
            tx_nonadj,
            upd_a_tid.value,
            (2,),
            "upsert",
            0,
            _make_row(upd_a_tid, rev=2, phase="running", name="upd-a").to_dict(),
        ),
        MonotonicDelta(
            tx_nonadj,
            upd_c_tid.value,
            (2,),
            "upsert",
            0,
            _make_row(upd_c_tid, rev=2, phase="failed", name="upd-c").to_dict(),
        ),
    )
    assert obs_index.apply_task_deltas(scope, tx_nonadj, deltas, actor=actor) == "published"
    m2 = obs_index.read_shard_manifest(shard_hex)
    assert m2 is not None
    refs2 = [r for r in obs_index.iter_manifest_page_refs(shard_hex, m2) if r.min_key[0] == "0"]
    assert len(refs2) == len(refs1)
    assert refs2[1:-1] == refs1[1:-1]
    assert refs2[0].page_path != refs1[0].page_path
    assert refs2[-1].page_path != refs1[-1].page_path
    for prev_ref, curr_ref in zip(refs2, refs2[1:]):
        assert prev_ref.max_key < curr_ref.min_key

    rows = {r.task_id: r for r in obs_index.read_shard_rows(shard_hex)}
    assert del_tid.value not in rows
    assert rows[upd_a_tid.value].phase == "running"
    assert rows[mid_tid.value].phase == "queued"
    assert rows[upd_c_tid.value].phase == "failed"


def test_check_health_readonly_detects_missing_and_corrupt_pages(tmp_path: Path) -> None:
    _layout, _store, proj_store, _task_store, _ptx, obs_index, _verifier = _setup_env(tmp_path)
    actor = _actor()
    shard_hex = "0d"
    tid = _find_task_ids_in_same_shard(shard_hex, 1)[0]
    scope = observation_shard_scope_key(tid)

    tx = kernel.TxId("tx-health-page")
    _register_pending_task_tx(proj_store, scope, tx, tid, min_source_rev=1)
    assert (
        obs_index.apply_task_deltas(
            scope,
            tx,
            (MonotonicDelta(tx, tid.value, (1,), "upsert", 0, _make_row(tid, rev=1).to_dict()),),
            actor=actor,
        )
        == "published"
    )
    manifest = obs_index.read_shard_manifest(shard_hex)
    assert manifest is not None
    page_ref = obs_index.iter_manifest_page_refs(shard_hex, manifest)[0]
    page_file = obs_index.cow_store_for_shard(shard_hex)._base_dir / page_ref.page_path

    with storage.read_only_guard("health_ok"):
        ok = obs_index.check_health_readonly(shard_hex)[0]
        assert ok.healthy is True
        assert ok.entry_count == 1
        assert ok.coverage.state is CoverageState.VERIFIED

    # Tamper page payload content -> CORRUPT & healthy=False.
    raw_page = page_file.read_bytes()
    assert b"task-" in raw_page
    page_file.write_bytes(raw_page.replace(b"task-", b"hack-", 1))
    with storage.read_only_guard("health_corrupt"):
        bad = obs_index.check_health_readonly(shard_hex)[0]
        assert bad.healthy is False
        assert bad.coverage.state is CoverageState.UNVERIFIED
        assert bad.coverage.verdict is kernel.ProofVerdict.CORRUPT

    # Delete page file -> CORRUPT & healthy=False.
    page_file.unlink()
    with storage.read_only_guard("health_missing"):
        missing = obs_index.check_health_readonly(shard_hex)[0]
        assert missing.healthy is False
        assert missing.coverage.state is CoverageState.UNVERIFIED
        assert missing.coverage.verdict is kernel.ProofVerdict.CORRUPT


def test_interrupted_page_write_recovers_on_identical_and_modified_retry(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.projections.observation.index import _pack_view_pages
    from qqtools.plugins.qexp.projections.observation.layout import primary_key

    _layout, _store, proj_store, _task_store, _ptx, obs_index, _verifier = _setup_env(tmp_path)
    actor = _actor()
    shard_hex = "0b"
    t1, t2 = _find_task_ids_in_same_shard(shard_hex, 2)
    scope = observation_shard_scope_key(t1)

    tx1 = kernel.TxId("tx-int-1")
    _register_pending_task_tx(proj_store, scope, tx1, t1, min_source_rev=1)
    fence1 = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence1 is not None
    cow = obs_index.cow_store_for_shard(shard_hex)
    row1 = _make_row(t1, rev=1, name="orig-1")

    # Simulate crash after writing the page at rev=(fence1.rev + 1) before advancing the fence.
    _pack_view_pages(
        cow,
        "0",
        fence1.scope_incarnation.value,
        fence1.rev.value + 1,
        [(primary_key(row1.task_id), row1.to_dict())],
    )

    # (a) Identical delta replay succeeds via byte-identical reuse.
    assert (
        obs_index.apply_task_deltas(
            scope,
            tx1,
            (MonotonicDelta(tx1, t1.value, (1,), "upsert", 0, row1.to_dict()),),
            actor=actor,
        )
        == "published"
    )

    # (b) Modified delta replay at the same fence rev succeeds via content-addressed filename.
    tx2 = kernel.TxId("tx-int-2")
    _register_pending_task_tx(proj_store, scope, tx2, t2, min_source_rev=1)
    fence2 = proj_store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence2 is not None
    row2_stale = _make_row(t2, rev=1, name="crashed-draft")
    row2_final = _make_row(t2, rev=1, name="final-retry")
    stale_items = sorted(
        [(primary_key(row1.task_id), row1.to_dict()), (primary_key(row2_stale.task_id), row2_stale.to_dict())],
        key=lambda kv: kv[0],
    )
    _pack_view_pages(cow, "0", fence2.scope_incarnation.value, fence2.rev.value + 1, stale_items)

    assert (
        obs_index.apply_task_deltas(
            scope,
            tx2,
            (MonotonicDelta(tx2, t2.value, (1,), "upsert", 0, row2_final.to_dict()),),
            actor=actor,
        )
        == "published"
    )
    rows = {r.task_id: r for r in obs_index.read_shard_rows(shard_hex)}
    assert rows[t2.value].name == "final-retry"
