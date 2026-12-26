"""Integration tests for ``qexp_v2.projections.coverage.publisher`` (G2-PR02)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections.coverage import (
    CoverageStatus,
    CoverageVerifier,
    CowPageStore,
    DeletionFloor,
    LeafApplyResult,
    MonotonicDelta,
    MonotonicProjectionPublisher,
    apply_monotonic_map_deltas,
    default_leaf_base_dir,
    is_delta_monotonic,
    projection_leaf_lock_key,
)

_UTC = datetime(2026, 12, 21, 17, 0, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T17:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-pub-01")
_MACHINE = kernel.MachineName("gpu-01")
_RUNTIME_ID = kernel.RuntimeId("a" * 64)
_SCOPE = kernel.ScopeKey("obs:0a")


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=_MACHINE,
        capabilities=caps,
        runtime_id=_RUNTIME_ID if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _setup_project(
    tmp_path: Path,
    name: str = "shared",
) -> tuple[project.ProjectLayout, storage.DurableStore, project.ProjectStore, project.ScopeFenceStore]:
    root = tmp_path / name / ".qexp"
    store = storage.DurableStore()
    proj_store = project.ProjectStore(root, storage=store)
    proj_store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = proj_store.layout
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks)
    return layout, store, proj_store, fences


class _RecordingProjectStore(project.ProjectStore):
    """ProjectStore wrapper asserting lock invariants across handoff boundaries."""

    def __init__(self, shared_root: Path, *, storage: storage.DurableStore, scope_key: kernel.ScopeKey) -> None:
        super().__init__(shared_root, storage=storage)
        self._observed_scope_key = scope_key
        self.clear_held_ranks: list[tuple[tuple[int, str], ...]] = []
        self.rebuild_held_ranks: list[tuple[tuple[int, str], ...]] = []
        self.resolve_held_ranks: list[tuple[tuple[int, str], ...]] = []

    def _held_snapshot(self) -> tuple[tuple[int, str], ...]:
        return tuple((key.rank, mode) for key, mode in self.locks.held_locks())

    def clear_scope_tx(
        self,
        req: project.ClearScopeTxRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> project.ScopeFenceSnapshot:
        held = self._held_snapshot()
        self.clear_held_ranks.append(held)
        assert (10, "shared") in held
        assert (81, "exclusive") in held
        assert all(rank != 90 for rank, _ in held)
        return super().clear_scope_tx(req, actor=actor, fence=fence)

    def commit_scope_rebuild(
        self,
        req: project.CommitScopeRebuildRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> project.ScopeFenceSnapshot:
        held = self._held_snapshot()
        self.rebuild_held_ranks.append(held)
        assert (10, "shared") in held
        assert (81, "exclusive") in held
        assert all(rank != 90 for rank, _ in held)
        return super().commit_scope_rebuild(req, actor=actor, fence=fence)

    def resolve_or_seal_tx(
        self,
        req: project.ReconcileTxRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
        updated_at: datetime | str | None = None,
    ) -> project.Resolution:
        held = self._held_snapshot()
        self.resolve_held_ranks.append(held)
        assert held == ()
        return super().resolve_or_seal_tx(req, actor=actor, fence=fence, updated_at=updated_at)


class _MapLeafApplier:
    """Test LeafApplier storing entries and DeletionFloors in CoW manifests."""

    def __init__(
        self,
        layout: project.ProjectLayout,
        scope_key: kernel.ScopeKey,
        *,
        storage: storage.DurableStore,
        locks: project.ProjectLockManager,
        incarnation: str,
    ) -> None:
        self._cow = CowPageStore(
            default_leaf_base_dir(layout, scope_key),
            project_id=_PROJECT_ID,
            domain=project.scope_domain(scope_key),
            scope_key=scope_key,
            storage=storage,
        )
        self._leaf_key = projection_leaf_lock_key(layout, scope_key)
        self._locks = locks
        self._incarnation = incarnation
        self.calls: list[bool] = []
        self.next_rev = 0

    def read_state(
        self,
        manifest_rel: str,
        manifest_digest: kernel.Digest | None = None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, DeletionFloor]]:
        manifest = self._cow.read_manifest(manifest_rel, expected_digest=manifest_digest)
        entries = dict(manifest.get("entries", {}))
        floors = {k: DeletionFloor.from_dict(v) for k, v in manifest.get("deletion_floors", {}).items()}
        return entries, floors

    def apply_to_leaf(
        self,
        current_manifest: Mapping[str, Any] | None,
        deltas: Sequence[MonotonicDelta],
        *,
        clear_all_floors: bool,
    ) -> LeafApplyResult:
        self._locks.assert_held(self._locks.schema_key(), min_mode="shared")
        self._locks.assert_held(self._leaf_key, min_mode="exclusive")
        self.calls.append(clear_all_floors)

        entries: Mapping[str, Mapping[str, Any]] = {} if current_manifest is None else current_manifest["entries"]
        floors_raw: Mapping[str, Any] = {} if current_manifest is None else current_manifest["deletion_floors"]
        floors = {k: DeletionFloor.from_dict(v) for k, v in floors_raw.items()}

        next_entries, next_floors, changed = apply_monotonic_map_deltas(
            entries,
            floors,
            deltas,
            clear_all_floors=clear_all_floors,
        )
        if not changed:
            return LeafApplyResult(view_root=None, view_root_digest=None, changed=False)

        self.next_rev += 1
        rel, digest = self._cow.write_manifest(
            incarnation=self._incarnation,
            rev=self.next_rev,
            page_refs=(),
            extra_fields={
                "entries": next_entries,
                "deletion_floors": {k: v.to_dict() for k, v in sorted(next_floors.items())},
            },
        )
        return LeafApplyResult(view_root=rel, view_root_digest=digest, changed=True)


def _bump_scope(
    proj_store: project.ProjectStore,
    scope_key: kernel.ScopeKey,
    tx_name: str,
    *,
    subject_id: str = "0123456789ab",
    entity_kind: project.ScopeEntityKind = "task",
    subject_kind: kernel.TxSubjectKind | None = kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
    min_source_rev: int = 1,
    op_kind: str = "upsert",
    permanent_delete: bool = False,
    registered_at: str = _UTC_STR,
) -> project.ScopeFenceSnapshot:
    return proj_store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            touches=(
                project.ScopeTouch(
                    scope_key=scope_key,
                    entity_kind=entity_kind,
                    subject_kind=subject_kind,
                    subject_id=subject_id,
                    min_source_rev=min_source_rev,
                    op_kind=op_kind,
                    permanent_delete=permanent_delete,
                ),
            ),
            tx_id=kernel.TxId(tx_name),
            updated_at=registered_at,
        ),
        actor=_actor(),
    )[0]


def _seed_task(
    layout: project.ProjectLayout,
    store: storage.DurableStore,
    proj_store: project.ProjectStore,
    task_id: kernel.TaskId,
    *,
    actor: kernel.VerifiedActor,
    tx_id: kernel.TxId | None = None,
    record_committed_decision: bool = False,
) -> storage.CellSnapshot:
    tasks = project.TaskCellStore(layout, storage=store, locks=proj_store.locks)
    tx = project.ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=proj_store.locks,
    )
    resolved_tx = tx_id if tx_id is not None else kernel.TxId("tx-seed-task")
    spec_payload = {"argv": ["echo", "ok"]}
    spec_digest = kernel.Digest(storage.canonical_json_digest(spec_payload))
    decisions = project.TxDecisionTable()
    if record_committed_decision:
        decisions = project.TxDecisionTable(
            hot={
                resolved_tx.value: project.TxDecisionRecord(
                    tx_id=resolved_tx,
                    subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    op_kind="upsert",
                    outcome="committed",
                    commit_nonce="0" * 32,
                    input_digest=spec_digest,
                    rev=1,
                    summary={"current_disposition": "task_workload_mutation_committed"},
                )
            }
        )
    agg = project.TaskAggregate(
        task_id=task_id,
        name="train-job",
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
        phase="queued",
        phase_changed_at=_UTC_STR,
        spec_ref=project.TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=spec_digest,
            inline_spec=spec_payload,
        ),
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
        scheduling=project.TaskSchedulingState(queue_rank=10),
        actor=project.TaskActor.from_verified(actor),
        tx_decisions=decisions,
    )
    result = tasks.publish_task_via_tx(
        tx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=resolved_tx,
        build_update=lambda _cur: (agg, lambda: None, ()),
        scope_touches=(),
        actor=actor,
        updated_at=_UTC_STR,
    )
    assert result.outcome == "won"
    assert result.snapshot is not None
    return result.snapshot


def test_out_of_order_v6_before_v5_and_lock_handoff(tmp_path: Path) -> None:
    store = storage.DurableStore()
    root = tmp_path / "ooo" / ".qexp"
    spy_store = _RecordingProjectStore(root, storage=store, scope_key=_SCOPE)
    actor = _actor()
    spy_store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    layout = spy_store.layout
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=spy_store.locks)

    _bump_scope(spy_store, _SCOPE, "tx1", min_source_rev=5)
    bumped = _bump_scope(spy_store, _SCOPE, "tx2", min_source_rev=6)

    applier = _MapLeafApplier(
        layout,
        _SCOPE,
        storage=store,
        locks=spy_store.locks,
        incarnation=bumped.scope_incarnation.value,
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        spy_store,
        project_id=_PROJECT_ID,
        storage=store,
        locks=spy_store.locks,
        scope_fences=fences,
    )

    assert is_delta_monotonic((6, 0), None, None) is True
    assert is_delta_monotonic((5, 0), (6, 0), None) is False

    # v6 arrives first while tx1 is still pending -> covered_rev stays 0 (not clean yet).
    out_v6 = pub.publish_deltas(
        _SCOPE,
        kernel.TxId("tx2"),
        (
            MonotonicDelta(
                tx_id=kernel.TxId("tx2"),
                entity_id="0123456789ab",
                source_rev=(6, 0),
                op="upsert",
                payload={"source_task_rev": 6, "tombstone_bit": 0, "queue_rank": -1},
            ),
        ),
        applier=applier,
        actor=actor,
    )
    assert out_v6 == "published"
    mid = fences.read_scope_fence(_SCOPE)
    assert mid is not None
    assert mid.pending_empty is False
    assert mid.covered_rev == 0
    assert applier.calls == [False]

    # v5 arrives second -> suppressed by monotonicity, returns noop_monotonic, clears final pending.
    out_v5 = pub.publish_deltas(
        _SCOPE,
        kernel.TxId("tx1"),
        (
            MonotonicDelta(
                tx_id=kernel.TxId("tx1"),
                entity_id="0123456789ab",
                source_rev=(5, 0),
                op="upsert",
                payload={"source_task_rev": 5, "tombstone_bit": 0, "queue_rank": 100},
            ),
        ),
        applier=applier,
        actor=actor,
    )
    assert out_v5 == "noop_monotonic"
    assert applier.calls == [False, True]
    assert len(spy_store.clear_held_ranks) == 2

    final = fences.read_scope_fence(_SCOPE)
    assert final is not None
    assert final.pending_empty is True
    assert final.covered_rev == final.rev.value
    assert final.view_root is not None
    entries, floors = applier.read_state(final.view_root, final.view_root_digest)
    assert entries == {"0123456789ab": {"source_task_rev": 6, "tombstone_bit": 0, "queue_rank": -1}}
    assert floors == {}

    verifier = CoverageVerifier(
        layout,
        project_id=_PROJECT_ID,
        reader=spy_store.reader,
        storage=store,
        locks=spy_store.locks.hierarchy,
    )
    status, vec, dirty = verifier.capture_vector("observation", (_SCOPE,))
    assert status is CoverageStatus.VERIFIED
    assert dirty == ()
    assert vec is not None and vec.is_clean() is True


def test_permanent_delete_resurrection_guard_tie_break_and_full_floor_clear(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "delete-floors")
    actor = _actor()
    _bump_scope(proj_store, _SCOPE, "tx-live", min_source_rev=6)
    _bump_scope(proj_store, _SCOPE, "tx-clean", min_source_rev=6, op_kind="delete", permanent_delete=True)
    _bump_scope(proj_store, _SCOPE, "tx-stale-same", min_source_rev=6)
    bumped = _bump_scope(proj_store, _SCOPE, "tx-stale-old", min_source_rev=5)

    applier = _MapLeafApplier(
        layout,
        _SCOPE,
        storage=store,
        locks=proj_store.locks,
        incarnation=bumped.scope_incarnation.value,
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store,
        project_id=_PROJECT_ID,
        storage=store,
        locks=proj_store.locks,
        scope_fences=fences,
    )

    # Initial upsert (6, 0) lands.
    assert (
        pub.publish_deltas(
            _SCOPE,
            kernel.TxId("tx-live"),
            (
                MonotonicDelta(
                    tx_id=kernel.TxId("tx-live"),
                    entity_id="task-a",
                    source_rev=(6, 0),
                    op="upsert",
                    payload={"source_task_rev": 6, "tombstone_bit": 0},
                ),
            ),
            applier=applier,
            actor=actor,
        )
        == "published"
    )
    # Permanent cleanup (6, 1) beats live (6, 0) and records DeletionFloor((6,), 1).
    assert (
        pub.publish_deltas(
            _SCOPE,
            kernel.TxId("tx-clean"),
            (
                MonotonicDelta(
                    tx_id=kernel.TxId("tx-clean"),
                    entity_id="task-a",
                    source_rev=(6, 1),
                    op="delete",
                    tombstone_bit=1,
                ),
            ),
            applier=applier,
            actor=actor,
        )
        == "published"
    )
    snap_after_clean = fences.read_scope_fence(_SCOPE)
    assert snap_after_clean is not None and snap_after_clean.view_root is not None
    entries, floors = applier.read_state(snap_after_clean.view_root, snap_after_clean.view_root_digest)
    assert entries == {}
    assert floors == {"task-a": DeletionFloor(rev=(6,), tombstone_bit=1)}

    # Same-rev (6, 0) upsert is suppressed; floor persists because tx-stale-old is still pending.
    assert (
        pub.publish_deltas(
            _SCOPE,
            kernel.TxId("tx-stale-same"),
            (
                MonotonicDelta(
                    tx_id=kernel.TxId("tx-stale-same"),
                    entity_id="task-a",
                    source_rev=(6, 0),
                    op="upsert",
                    payload={"source_task_rev": 6, "tombstone_bit": 0},
                ),
            ),
            applier=applier,
            actor=actor,
        )
        == "noop_monotonic"
    )
    snap_mid = fences.read_scope_fence(_SCOPE)
    assert snap_mid is not None and snap_mid.view_root is not None
    entries_mid, floors_mid = applier.read_state(snap_mid.view_root, snap_mid.view_root_digest)
    assert entries_mid == {}
    assert floors_mid == {"task-a": DeletionFloor(rev=(6,), tombstone_bit=1)}

    # Older (5, 0) upsert is suppressed AND clearing final pending triggers clear_all_floors=True!
    assert (
        pub.publish_deltas(
            _SCOPE,
            kernel.TxId("tx-stale-old"),
            (
                MonotonicDelta(
                    tx_id=kernel.TxId("tx-stale-old"),
                    entity_id="task-a",
                    source_rev=(5, 0),
                    op="upsert",
                    payload={"source_task_rev": 5, "tombstone_bit": 0},
                ),
            ),
            applier=applier,
            actor=actor,
        )
        == "published"
    )
    snap_done = fences.read_scope_fence(_SCOPE)
    assert snap_done is not None and snap_done.view_root is not None
    assert snap_done.pending_empty is True
    assert snap_done.covered_rev == snap_done.rev.value
    entries_done, floors_done = applier.read_state(snap_done.view_root, snap_done.view_root_digest)
    assert entries_done == {}
    assert floors_done == {}


def test_reverse_out_of_order_resume_v7_blocks_delayed_pause_delete_v6(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "reverse-ooo")
    actor = _actor()
    _bump_scope(proj_store, _SCOPE, "tx-pause-6", min_source_rev=6, op_kind="delete")
    bumped = _bump_scope(proj_store, _SCOPE, "tx-resume-7", min_source_rev=7, op_kind="upsert")
    applier = _MapLeafApplier(
        layout,
        _SCOPE,
        storage=store,
        locks=proj_store.locks,
        incarnation=bumped.scope_incarnation.value,
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store,
        project_id=_PROJECT_ID,
        storage=store,
        locks=proj_store.locks,
        scope_fences=fences,
    )

    assert (
        pub.publish_deltas(
            _SCOPE,
            kernel.TxId("tx-resume-7"),
            (
                MonotonicDelta(
                    tx_id=kernel.TxId("tx-resume-7"),
                    entity_id="task-r",
                    source_rev=(7, 0),
                    op="upsert",
                    payload={"source_task_rev": 7, "tombstone_bit": 0, "paused": False},
                ),
            ),
            applier=applier,
            actor=actor,
        )
        == "published"
    )
    assert (
        pub.publish_deltas(
            _SCOPE,
            kernel.TxId("tx-pause-6"),
            (
                MonotonicDelta(
                    tx_id=kernel.TxId("tx-pause-6"),
                    entity_id="task-r",
                    source_rev=(6, 0),
                    op="delete",
                ),
            ),
            applier=applier,
            actor=actor,
        )
        == "noop_monotonic"
    )
    final = fences.read_scope_fence(_SCOPE)
    assert final is not None and final.view_root is not None
    entries, floors = applier.read_state(final.view_root, final.view_root_digest)
    assert entries == {"task-r": {"source_task_rev": 7, "tombstone_bit": 0, "paused": False}}
    assert floors == {}


def test_reconcile_stalled_pending_seals_zombie_and_blocks_via_membership_gate(tmp_path: Path) -> None:
    store = storage.DurableStore()
    root = tmp_path / "stalled-seal" / ".qexp"
    spy_store = _RecordingProjectStore(root, storage=store, scope_key=_SCOPE)
    actor = _actor()
    spy_store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    layout = spy_store.layout
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=spy_store.locks)

    task_id = kernel.TaskId("0123456789ab")
    seeded = _seed_task(layout, store, spy_store, task_id, actor=actor)
    assert seeded.rev == 1

    # Simulate W1 marking ScopeFence pending before dying prior to Task CAS publish.
    bumped = _bump_scope(
        spy_store,
        _SCOPE,
        "tx-zombie-w1",
        subject_id=task_id.value,
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        min_source_rev=2,
    )
    applier = _MapLeafApplier(
        layout,
        _SCOPE,
        storage=store,
        locks=spy_store.locks,
        incarnation=bumped.scope_incarnation.value,
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        spy_store,
        project_id=_PROJECT_ID,
        storage=store,
        locks=spy_store.locks,
        scope_fences=fences,
    )

    resolutions = pub.reconcile_stalled_pending(
        _SCOPE,
        actor=actor,
        max_intents=8,
        project_reader=spy_store.reader,
        applier=applier,
    )
    assert len(resolutions) == 1
    assert resolutions[0].tx_id == kernel.TxId("tx-zombie-w1")
    assert resolutions[0].action == "noop_monotonic"
    assert resolutions[0].resolution_decision is kernel.TxDecisionStatus.SEALED_REJECTED
    assert resolutions[0].resolution_effect is kernel.EffectStatus.PROVEN_NO_EFFECT
    assert len(spy_store.resolve_held_ranks) == 1

    # ScopeFence is now clean, and W1 waking up hits the Pending-Membership Gate without touching rank 90.
    after = fences.read_scope_fence(_SCOPE)
    assert after is not None
    assert after.pending_empty is True
    assert after.covered_rev == after.rev.value

    calls_before = len(applier.calls)
    leaf_lock = projection_leaf_lock_key(layout, _SCOPE).path
    existed_before = leaf_lock.exists()
    zombie_outcome = pub.publish_deltas(
        _SCOPE,
        kernel.TxId("tx-zombie-w1"),
        (
            MonotonicDelta(
                tx_id=kernel.TxId("tx-zombie-w1"),
                entity_id=task_id.value,
                source_rev=(2, 0),
                op="upsert",
                payload={"source_task_rev": 2, "tombstone_bit": 0},
            ),
        ),
        applier=applier,
        actor=actor,
    )
    assert zombie_outcome == "already_reconciled"
    assert len(applier.calls) == calls_before
    assert leaf_lock.exists() == existed_before

    # W1's late CAS publish on the Task cell loses deterministically because sealed_rejected won.
    tasks = project.TaskCellStore(layout, storage=store, locks=spy_store.locks)
    tx = project.ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=spy_store.locks,
    )
    current = tasks.read_task(task_id, ensure_durable=True)
    assert current is not None and current.rev == kernel.Revision(2)
    late_res = tasks.publish_task_via_tx(
        tx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(1)),
        tx_id=kernel.TxId("tx-zombie-w1"),
        build_update=lambda cur: (cur, lambda: None, ()),  # type: ignore[arg-type,return-value]
        scope_touches=(),
        actor=actor,
        updated_at=_UTC_STR,
    )
    assert late_res.outcome == "lost"


def test_overflow_cold_pending_pages_and_final_clean_convergence(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "overflow")
    actor = _actor()
    total_intents = project.SCOPE_PENDING_MAX_ITEMS + 4
    bumped: project.ScopeFenceSnapshot | None = None
    for idx in range(total_intents):
        bumped = _bump_scope(
            proj_store,
            _SCOPE,
            f"tx-ovf-{idx:03d}",
            subject_id=f"task-{idx:03d}",
            min_source_rev=idx + 1,
            registered_at=f"2026-12-21T17:00:{idx:02d}Z",
        )
    assert bumped is not None
    assert bumped.overflow_root_ref is not None
    assert bumped.overflow_count > 0
    assert bumped.overflow_count == total_intents - len(bumped.pending)
    assert "tx-ovf-000" not in bumped.pending

    applier = _MapLeafApplier(
        layout,
        _SCOPE,
        storage=store,
        locks=proj_store.locks,
        incarnation=bumped.scope_incarnation.value,
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store,
        project_id=_PROJECT_ID,
        storage=store,
        locks=proj_store.locks,
        scope_fences=fences,
    )
    all_pending = pub.read_all_pending_intents(_SCOPE, ensure_durable=True)
    assert len(all_pending) == total_intents
    assert all_pending[0].tx_id == kernel.TxId("tx-ovf-000")

    # Seed a permanent delete floor while overflow is populated.
    cold_tx = kernel.TxId("tx-ovf-000")
    assert (
        pub.publish_deltas(
            _SCOPE,
            cold_tx,
            (MonotonicDelta(tx_id=cold_tx, entity_id="task-000", source_rev=(2, 1), op="delete", tombstone_bit=1),),
            applier=applier,
            actor=actor,
        )
        == "published"
    )
    mid = fences.read_scope_fence(_SCOPE)
    assert mid is not None and mid.pending_empty is False and mid.covered_rev == 0
    assert mid.view_root is not None
    _, mid_floors = applier.read_state(mid.view_root, mid.view_root_digest)
    assert mid_floors == {"task-000": DeletionFloor(rev=(2,), tombstone_bit=1)}

    # Drain remaining 35 intents except the very last one; floor must persist and covered_rev stay 0.
    for idx in range(1, total_intents - 1):
        out = pub.publish_deltas(
            _SCOPE,
            kernel.TxId(f"tx-ovf-{idx:03d}"),
            (),
            applier=applier,
            actor=actor,
        )
        assert out == "noop_monotonic"
    before_last = fences.read_scope_fence(_SCOPE)
    assert before_last is not None and before_last.pending_empty is False and before_last.covered_rev == 0
    assert before_last.view_root is not None
    _, before_last_floors = applier.read_state(before_last.view_root, before_last.view_root_digest)
    assert before_last_floors == {"task-000": DeletionFloor(rev=(2,), tombstone_bit=1)}

    # Clear the final intent -> clear_all_floors=True empties deletion_floors and advances covered_rev == rev!
    last_out = pub.publish_deltas(
        _SCOPE,
        kernel.TxId(f"tx-ovf-{total_intents - 1:03d}"),
        (),
        applier=applier,
        actor=actor,
    )
    assert last_out == "published"
    final = fences.read_scope_fence(_SCOPE)
    assert final is not None and final.pending_empty is True and final.covered_rev == final.rev.value
    assert final.view_root is not None
    _, final_floors = applier.read_state(final.view_root, final.view_root_digest)
    assert final_floors == {}


def test_reconcile_stalled_pending_samples_cold_overflow_and_handles_missing_task(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "ovf-reconcile")
    actor = _actor()
    for idx in range(project.SCOPE_PENDING_MAX_ITEMS + 2):
        _bump_scope(
            proj_store,
            _SCOPE,
            f"tx-r-{idx:03d}",
            subject_id=f"{idx:012x}",
            min_source_rev=1,
            registered_at=f"2026-12-21T17:01:{idx:02d}Z",
        )
    bumped = fences.read_scope_fence(_SCOPE)
    assert bumped is not None and bumped.overflow_count > 0
    assert "tx-r-000" not in bumped.pending
    overflow_before = bumped.overflow_count
    applier = _MapLeafApplier(
        layout,
        _SCOPE,
        storage=store,
        locks=proj_store.locks,
        incarnation=bumped.scope_incarnation.value,
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store,
        project_id=_PROJECT_ID,
        storage=store,
        locks=proj_store.locks,
        scope_fences=fences,
    )
    results = pub.reconcile_stalled_pending(_SCOPE, actor=actor, max_intents=3, applier=applier)
    assert [r.tx_id.value for r in results] == ["tx-r-000", "tx-r-001", "tx-r-002"]
    assert all(r.action == "skipped_unknown" for r in results)
    after = fences.read_scope_fence(_SCOPE)
    assert after is not None and after.overflow_count == overflow_before
    assert after.covered_rev == 0


def test_commit_rebuild_switches_incarnation_and_releases_rank_90_before_project_store(tmp_path: Path) -> None:
    store = storage.DurableStore()
    root = tmp_path / "rebuild" / ".qexp"
    spy_store = _RecordingProjectStore(root, storage=store, scope_key=_SCOPE)
    actor = _actor()
    spy_store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    layout = spy_store.layout
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=spy_store.locks)

    bumped = _bump_scope(spy_store, _SCOPE, "tx-old", min_source_rev=1)
    old_inc = bumped.scope_incarnation
    new_inc = kernel.Incarnation("rebuilt-" + "1" * 24)
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        spy_store,
        project_id=_PROJECT_ID,
        storage=store,
        locks=spy_store.locks,
        scope_fences=fences,
    )

    def _writer(cow: CowPageStore, inc: kernel.Incarnation) -> tuple[str, kernel.Digest]:
        spy_store.locks.assert_held(projection_leaf_lock_key(layout, _SCOPE), min_mode="exclusive")
        return cow.write_manifest(
            incarnation=inc.value,
            rev=1,
            page_refs=(),
            extra_fields={"entries": {"task-1": {"source_task_rev": 3, "tombstone_bit": 0}}, "deletion_floors": {}},
        )

    rebuild = pub.commit_rebuild(
        _SCOPE,
        new_inc,
        expected_rev=kernel.ExpectedRevision(bumped.rev),
        covered_rev=bumped.rev.value + 1,
        clear_tx_ids=(kernel.TxId("tx-old"),),
        actor=actor,
        rebuild_writer=_writer,
    )
    assert rebuild.scope_incarnation == new_inc
    assert rebuild.scope_incarnation != old_inc
    assert rebuild.snapshot.pending_empty is True
    assert rebuild.snapshot.covered_rev == rebuild.snapshot.rev.value
    assert rebuild.view_root is not None
    assert rebuild.view_root_digest is not None
    assert len(spy_store.rebuild_held_ranks) == 1

    # Old-incarnation writer hits incarnation_mismatch when a new pending tx exists.
    _bump_scope(spy_store, _SCOPE, "tx-after-rebuild", min_source_rev=4)
    applier = _MapLeafApplier(
        layout,
        _SCOPE,
        storage=store,
        locks=spy_store.locks,
        incarnation=new_inc.value,
    )
    mismatch = pub.publish_deltas(
        _SCOPE,
        kernel.TxId("tx-after-rebuild"),
        (),
        applier=applier,
        actor=actor,
        expected_incarnation=old_inc.value,
    )
    assert mismatch == "incarnation_mismatch"
    assert applier.calls == []


def test_reconcile_omitted_builders_do_not_clear_committed_or_winning_intents(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "omit-builders")
    actor = _actor()
    task_id = kernel.TaskId("0123456789cd")
    _seed_task(layout, store, proj_store, task_id, actor=actor, record_committed_decision=True)
    _bump_scope(
        proj_store,
        _SCOPE,
        "tx-seed-task",
        subject_id=task_id.value,
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        min_source_rev=1,
        registered_at="2026-12-21T17:10:00Z",
    )
    _bump_scope(
        proj_store,
        _SCOPE,
        "tx-sub-committed",
        entity_kind="submission",
        subject_kind=None,
        subject_id="op-sub-committed",
        min_source_rev=1,
        registered_at="2026-12-21T17:10:01Z",
    )
    bumped = _bump_scope(
        proj_store,
        _SCOPE,
        "tx-dep-win",
        entity_kind="dependency",
        subject_kind=None,
        subject_id="dep-graph",
        min_source_rev=1,
        registered_at="2026-12-21T17:10:02Z",
    )

    class _FakeReader:
        def __init__(self, real: project.ProjectTruthReader) -> None:
            self._real = real

        def read_task(self, tid: kernel.TaskId, *, ensure_durable: bool = False) -> project.TaskAggregate | None:
            return self._real.read_task(tid, ensure_durable=ensure_durable)

        def read_task_tombstone(
            self, tid: kernel.TaskId, *, ensure_durable: bool = False
        ) -> project.TaskTombstone | None:
            return self._real.read_task_tombstone(tid, ensure_durable=ensure_durable)

        def read_submission_manifest(self, op_id: kernel.OperationId, *, ensure_durable: bool = False) -> Any:
            return type("FakeManifest", (), {"state": "COMMITTED"})()

        def read_dependency_graph(self, *, ensure_durable: bool = False) -> Any:
            ref = type("FakeTxRef", (), {"tx_id": kernel.TxId("tx-dep-win")})()
            return type("FakeGraph", (), {"graph_rev": 3, "latest_tx_ref": ref, "unmaterialized_tx_refs": ()})()

    applier = _MapLeafApplier(
        layout, _SCOPE, storage=store, locks=proj_store.locks, incarnation=bumped.scope_incarnation.value
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks, scope_fences=fences
    )
    results = pub.reconcile_stalled_pending(
        _SCOPE,
        actor=actor,
        max_intents=8,
        project_reader=_FakeReader(proj_store.reader),  # type: ignore[arg-type]
        applier=applier,
    )
    assert [r.action for r in results] == [
        "skipped_unmaterializable",
        "skipped_unmaterializable",
        "skipped_unmaterializable",
    ]
    assert results[0].resolution_decision is kernel.TxDecisionStatus.COMMITTED
    after = fences.read_scope_fence(_SCOPE)
    assert after is not None
    assert set(after.pending) == {"tx-seed-task", "tx-sub-committed", "tx-dep-win"}
    assert after.covered_rev == 0
    assert applier.calls == []

    # ABORTED submission with omitted builder also preserves pending (never clears without cleanup).
    class _AbortedSubReader(_FakeReader):
        def read_submission_manifest(self, op_id: kernel.OperationId, *, ensure_durable: bool = False) -> Any:
            return type("FakeManifest", (), {"state": "ABORTED"})()

    aborted_res = pub.reconcile_stalled_pending(
        _SCOPE,
        actor=actor,
        max_intents=8,
        project_reader=_AbortedSubReader(proj_store.reader),  # type: ignore[arg-type]
        applier=applier,
    )
    assert all(r.action == "skipped_unmaterializable" for r in aborted_res)
    aborted_after = fences.read_scope_fence(_SCOPE)
    assert aborted_after is not None and "tx-sub-committed" in aborted_after.pending

    # With submission_delta_builder provided, ABORTED submission invokes builder and clears cleanly.
    seen_aborted: list[str] = []

    def _sub_cleanup_builder(intent: project.PendingTxIntent, manifest: Any) -> tuple[MonotonicDelta, ...]:
        seen_aborted.append(manifest.state)
        return ()

    cleaned_res = pub.reconcile_stalled_pending(
        _SCOPE,
        actor=actor,
        max_intents=8,
        project_reader=_AbortedSubReader(proj_store.reader),  # type: ignore[arg-type]
        applier=applier,
        submission_delta_builder=_sub_cleanup_builder,
    )
    assert seen_aborted == ["ABORTED"]
    assert any(r.tx_id == kernel.TxId("tx-sub-committed") and r.action == "noop_monotonic" for r in cleaned_res)


def test_reconcile_does_not_overwrite_newer_domain_meta_on_concurrent_fence_advance(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "stale-meta")
    actor = _actor()
    gather_scope = kernel.ScopeKey("ready:gather.gpu-01")
    _bump_scope(
        proj_store,
        gather_scope,
        "tx-gather-1",
        entity_kind="gather",
        subject_kind=None,
        subject_id=_MACHINE.value,
        min_source_rev=1,
    )
    d2_digest = "d" * 64

    class _InterleavingReader:
        def __init__(self, real: project.ProjectTruthReader) -> None:
            self._real = real

        def read_gather_slot(self, machine_name: kernel.MachineName, *, ensure_durable: bool = False) -> Any:
            # Writer B advances fence.rev and publishes newer domain_meta D2 before Step 3 runs.
            proj_store.bump_scope_fences(
                project.BumpScopeFencesRequest(
                    touches=(
                        project.ScopeTouch(
                            scope_key=gather_scope,
                            entity_kind="group",
                            subject_id="grp-b",
                            min_source_rev=9,
                            op_kind="upsert",
                            domain_meta_updates={"group_epoch_digest": d2_digest, "gather_rev": 9},
                        ),
                    ),
                    tx_id=kernel.TxId("tx-writer-b"),
                    updated_at=_UTC_STR,
                ),
                actor=actor,
            )
            return type("FakeSlot", (), {"rev": kernel.Revision(2), "generation": 99})()

    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks, scope_fences=fences
    )
    results = pub.reconcile_stalled_pending(
        gather_scope,
        actor=actor,
        max_intents=4,
        project_reader=_InterleavingReader(proj_store.reader),  # type: ignore[arg-type]
    )
    assert len(results) == 1
    assert results[0].action == "fence_rev_changed"
    after = fences.read_scope_fence(gather_scope)
    assert after is not None
    assert after.domain_meta["gather_rev"] == 9
    assert after.domain_meta["group_epoch_digest"] == d2_digest
    assert "tx-gather-1" in after.pending


def test_reconcile_gather_uses_slot_rev_not_generation(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "gather-rev")
    actor = _actor()
    gather_scope = kernel.ScopeKey("ready:gather.gpu-01")
    _bump_scope(
        proj_store,
        gather_scope,
        "tx-gather-rev",
        entity_kind="gather",
        subject_kind=None,
        subject_id=_MACHINE.value,
        min_source_rev=5,
    )

    class _FakeGatherReader:
        def read_gather_slot(self, machine_name: kernel.MachineName, *, ensure_durable: bool = False) -> Any:
            return type("FakeSlot", (), {"rev": kernel.Revision(7), "generation": 2})()

    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks, scope_fences=fences
    )
    results = pub.reconcile_stalled_pending(
        gather_scope,
        actor=actor,
        max_intents=4,
        project_reader=_FakeGatherReader(),  # type: ignore[arg-type]
    )
    assert len(results) == 1
    assert results[0].action == "cleared"
    after = fences.read_scope_fence(gather_scope)
    assert after is not None
    assert after.domain_meta["gather_rev"] == 7
    assert after.pending_empty is True
    assert after.covered_rev == after.rev.value


def test_publish_deltas_rejects_mismatched_delta_tx_id_before_leaf_lock(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "tx-mismatch")
    actor = _actor()
    bumped = _bump_scope(proj_store, _SCOPE, "tx-b", min_source_rev=2)
    applier = _MapLeafApplier(
        layout, _SCOPE, storage=store, locks=proj_store.locks, incarnation=bumped.scope_incarnation.value
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks, scope_fences=fences
    )
    mismatched = MonotonicDelta(
        tx_id=kernel.TxId("tx-a"),
        entity_id="task-x",
        source_rev=(2, 0),
        op="upsert",
        payload={"source_task_rev": 2, "tombstone_bit": 0},
    )
    with pytest.raises(kernel.ValidationError) as exc_info:
        pub.publish_deltas(_SCOPE, kernel.TxId("tx-b"), (mismatched,), applier=applier, actor=actor)
    assert exc_info.value.code == "delta_tx_id_mismatch"
    assert applier.calls == []
    assert not projection_leaf_lock_key(layout, _SCOPE).path.exists()
    after = fences.read_scope_fence(_SCOPE)
    assert after is not None and "tx-b" in after.pending


def test_reconcile_stalled_pending_rotates_past_stuck_intents(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "rotate")
    actor = _actor()
    task_id = kernel.TaskId("0123456789ef")
    _seed_task(layout, store, proj_store, task_id, actor=actor)
    _bump_scope(
        proj_store,
        _SCOPE,
        "tx-prep-0",
        entity_kind="submission",
        subject_kind=None,
        subject_id="op-prep-0",
        min_source_rev=1,
        registered_at="2026-12-21T17:20:00Z",
    )
    _bump_scope(
        proj_store,
        _SCOPE,
        "tx-unk-1",
        entity_kind="task",
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id="000000000099",
        min_source_rev=1,
        registered_at="2026-12-21T17:20:01Z",
    )
    bumped = _bump_scope(
        proj_store,
        _SCOPE,
        "tx-seal-2",
        entity_kind="task",
        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=task_id.value,
        min_source_rev=2,
        registered_at="2026-12-21T17:20:02Z",
    )
    applier = _MapLeafApplier(
        layout, _SCOPE, storage=store, locks=proj_store.locks, incarnation=bumped.scope_incarnation.value
    )
    pub: MonotonicProjectionPublisher[MonotonicDelta] = MonotonicProjectionPublisher(
        proj_store, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks, scope_fences=fences
    )

    first = pub.reconcile_stalled_pending(_SCOPE, actor=actor, max_intents=2, applier=applier)
    assert [(r.tx_id.value, r.action) for r in first] == [
        ("tx-prep-0", "skipped_pending"),
        ("tx-unk-1", "skipped_unknown"),
    ]
    second = pub.reconcile_stalled_pending(_SCOPE, actor=actor, max_intents=2, applier=applier)
    assert [(r.tx_id.value, r.action) for r in second] == [
        ("tx-seal-2", "noop_monotonic"),
        ("tx-prep-0", "skipped_pending"),
    ]
    after = fences.read_scope_fence(_SCOPE)
    assert after is not None
    assert set(after.pending) == {"tx-prep-0", "tx-unk-1"}


def test_apply_monotonic_map_deltas_rejects_inconsistent_upsert_payload_rev() -> None:
    entries = {"task-1": {"source_task_rev": 6, "tombstone_bit": 0}}
    floors = {"task-2": DeletionFloor(rev=(4,), tombstone_bit=1)}
    bad_upsert = MonotonicDelta(
        tx_id=kernel.TxId("tx-bad"),
        entity_id="task-1",
        source_rev=(7, 0),
        op="upsert",
        payload={"source_task_rev": 3, "tombstone_bit": 0},
    )
    with pytest.raises(kernel.ValidationError) as exc_info:
        apply_monotonic_map_deltas(entries, floors, (bad_upsert,), clear_all_floors=False)
    assert exc_info.value.code == "payload_monotonic_key_mismatch"
    assert entries == {"task-1": {"source_task_rev": 6, "tombstone_bit": 0}}
    assert floors == {"task-2": DeletionFloor(rev=(4,), tombstone_bit=1)}


def test_only_permanent_delete_covers_matching_cleanup_prepare(tmp_path: Path) -> None:
    layout, store, proj_store, fences = _setup_project(tmp_path, "cleanup-coverage")
    scope = kernel.ScopeKey("ready:group.jobs")
    tid = "0123456789ab"
    for tx, subject, rev in (("prepare", tid, 6), ("newer", tid, 7), ("other", "0123456789ac", 6)):
        _bump_scope(proj_store, scope, tx, subject_id=subject, min_source_rev=rev, op_kind="prepare_task_cleanup")
    bumped = _bump_scope(proj_store, scope, "ordinary", min_source_rev=6, op_kind="delete")
    applier = _MapLeafApplier(
        layout, scope, storage=store, locks=proj_store.locks, incarnation=bumped.scope_incarnation.value
    )
    pub = MonotonicProjectionPublisher(
        proj_store, project_id=_PROJECT_ID, storage=store, locks=proj_store.locks, scope_fences=fences
    )

    def publish(name, bit):
        tx = kernel.TxId(name)
        delta = MonotonicDelta(tx, tid, (6, bit), "delete", tombstone_bit=bit)
        pub.publish_deltas(scope, tx, (delta,), applier=applier, actor=_actor())
        return fences.read_scope_fence(scope, ensure_durable=True)

    assert set(publish("ordinary", 0).pending) == {"prepare", "newer", "other"}
    _bump_scope(proj_store, scope, "final", min_source_rev=6, op_kind="task_cleanup", permanent_delete=True)
    final = publish("final", 1)
    assert set(final.pending) == {"newer", "other"}
    assert final.covered_rev < final.rev.value
