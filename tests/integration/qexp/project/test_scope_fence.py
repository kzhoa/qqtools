"""Integration tests for ``qexp_v2.project.scope_fence``."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    ConflictError,
    Digest,
    ExpectedRevision,
    FailClosedError,
    Incarnation,
    MachineName,
    PrincipalKind,
    Revision,
    ScopeKey,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.scope_fence import (
    SCOPE_PENDING_MAX_BYTES,
    SCOPE_PENDING_MAX_ITEMS,
    BumpScopeFencesRequest,
    ClearScopeTxRequest,
    CommitScopeRebuildRequest,
    PendingTxIntent,
    ScopeFenceSnapshot,
    ScopeFenceStore,
    ScopeOverflowRoot,
    ScopeTouch,
    SharedScopeFenceLockRank,
    scope_domain,
    scope_lock_rank,
)
from qqtools.plugins.qexp.storage import (
    DurableStore,
    LockOrderViolationError,
    MutationFence,
    MutationFenceError,
    StagingArea,
    VersionedCasCell,
    read_only_guard,
)

_UTC = datetime(2026, 12, 21, 9, 10, 0, tzinfo=timezone.utc)
_DIGEST_A = Digest("a" * 64)
_DIGEST_B = Digest("b" * 64)
_INC_A = Incarnation("1" * 32)
_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("gpu-01"))


def _make_store(tmp_path: Path) -> tuple[ProjectLayout, DurableStore, ProjectLockManager, ScopeFenceStore]:
    storage = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    identity = initialize_shared_root(root, storage=storage, created_at=_UTC)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    fences = ScopeFenceStore(layout, project_id=identity.project_id, storage=storage, locks=locks)
    return layout, storage, locks, fences


def test_all_scope_key_families_rank_path_and_view_root_enforcement(tmp_path: Path) -> None:
    layout, _, locks, fences = _make_store(tmp_path)

    cases = [
        (
            ScopeKey("ready:catalog"),
            "ready",
            SharedScopeFenceLockRank.SCOPE_ROOT,
            80,
            "scheduling/scopes/catalog",
            True,
        ),
        (
            ScopeKey("ready:gather.gpu-01"),
            "ready",
            SharedScopeFenceLockRank.SCOPE_SHARD,
            81,
            "scheduling/scopes/gather.gpu-01",
            True,
        ),
        (
            ScopeKey("ready:group.exp-a"),
            "ready",
            SharedScopeFenceLockRank.SCOPE_SHARD,
            81,
            "scheduling/scopes/group.exp-a",
            False,
        ),
        (
            ScopeKey("ready:machine.gpu-01"),
            "ready",
            SharedScopeFenceLockRank.SCOPE_SHARD,
            81,
            "scheduling/scopes/machine.gpu-01",
            False,
        ),
        (
            ScopeKey("ready:standalone"),
            "ready",
            SharedScopeFenceLockRank.SCOPE_SHARD,
            81,
            "scheduling/scopes/standalone",
            False,
        ),
        (
            ScopeKey("obs:0f"),
            "observation",
            SharedScopeFenceLockRank.SCOPE_SHARD,
            81,
            "indexes/observation/scopes/0f",
            False,
        ),
        (
            ScopeKey("dep:graph"),
            "dependency",
            SharedScopeFenceLockRank.SCOPE_ROOT,
            80,
            "indexes/dependency/scopes/graph",
            True,
        ),
        (
            ScopeKey("dep:00"),
            "dependency",
            SharedScopeFenceLockRank.SCOPE_SHARD,
            81,
            "indexes/dependency/scopes/00",
            False,
        ),
    ]

    for key, exp_domain, exp_rank, exp_rank_val, exp_dir_rel, forbids_view in cases:
        assert scope_domain(key) == exp_domain
        assert scope_lock_rank(key) is exp_rank
        assert locks.scope_key(key).rank == exp_rank_val
        assert layout.scope_dir(key) == layout.shared_root / exp_dir_rel

        if forbids_view:
            with pytest.raises(ValidationError) as exc_info:
                CommitScopeRebuildRequest(
                    scope_key=key,
                    expected_rev=ExpectedRevision(Revision(0)),
                    tx_id=TxId("tx-bad-view"),
                    covered_rev=1,
                    view_root="indexes/ready/bad/manifest.json",
                    view_root_digest=_DIGEST_A,
                )
            assert exc_info.value.code == "view_root_forbidden"
            with pytest.raises(ValidationError) as exc_info:
                CommitScopeRebuildRequest(
                    scope_key=key,
                    expected_rev=ExpectedRevision(Revision(0)),
                    tx_id=TxId("tx-bad-digest"),
                    covered_rev=1,
                    view_root=None,
                    view_root_digest=_DIGEST_A,
                )
            assert exc_info.value.code == "view_root_forbidden"
        else:
            with locks.acquire_specs(
                [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key))]
            ):
                snap = fences.commit_scope_rebuild(
                    CommitScopeRebuildRequest(
                        scope_key=key,
                        expected_rev=ExpectedRevision(Revision(0)),
                        tx_id=TxId("tx-view-ok"),
                        covered_rev=1,
                        view_root=f"indexes/{exp_domain}/manifest.v1.json",
                        view_root_digest=_DIGEST_A,
                        updated_at=_UTC,
                    ),
                    actor=_ACTOR,
                )
            assert snap.view_root == f"indexes/{exp_domain}/manifest.v1.json"
            assert snap.view_root_digest == _DIGEST_A


def test_mark_pending_pre_write_delete_and_non_task_routing(tmp_path: Path) -> None:
    layout, storage, locks, fences = _make_store(tmp_path)
    group_key = ScopeKey("ready:group.exp-a")
    dep_key = ScopeKey("dep:graph")

    with locks.acquire_specs(
        [
            LockSpec(locks.schema_key(), mode="shared", create=False),
            LockSpec(locks.scope_key(dep_key)),
            LockSpec(locks.scope_key(group_key)),
        ]
    ):
        del_snap = fences.mark_pending_pre_write(
            ScopeTouch(
                scope_key=group_key,
                entity_kind="task",
                subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
                subject_id="0123456789ab",
                min_source_rev=42,
                op_kind="finalize_task_cleanup",
                permanent_delete=True,
                domain_meta_updates={"group_epoch_digest": _DIGEST_B.value},
            ),
            tx_id=TxId("tx-del-1"),
            updated_at=_UTC,
        )
        assert del_snap.rev == Revision(1)
        assert not del_snap.pending_empty
        intent = del_snap.pending["tx-del-1"]
        assert intent.permanent_delete is True
        assert intent.min_source_rev == 42
        assert intent.subject_kind is TxSubjectKind.TASK_WORKLOAD_MUTATION
        assert del_snap.domain_meta["group_epoch_digest"] == _DIGEST_B.value

        # Verify Format-7 slim payload (no rev, min_deleted_rev, overflow_intent_ids, overflow_non_empty).
        raw_envelope = storage.read_json_limited(
            layout.scope_dir(group_key) / "v0000000001.json", max_bytes=16_384, record_type="scope_fence"
        )
        payload = raw_envelope["payload"]
        for forbidden in ("rev", "min_deleted_rev", "overflow_intent_ids", "overflow_non_empty"):
            assert forbidden not in payload
        assert raw_envelope["cell"]["rev"] == 1

        dep_snap = fences.mark_pending_pre_write(
            ScopeTouch(
                scope_key=dep_key,
                entity_kind="dependency",
                subject_kind=None,
                subject_id="graph",
                min_source_rev=7,
                expected_graph_rev=6,
                op_kind="edit_dependencies",
            ),
            tx_id=TxId("tx-dep-1"),
            updated_at=_UTC,
        )
        dep_intent = dep_snap.pending["tx-dep-1"]
        assert dep_intent.entity_kind == "dependency"
        assert dep_intent.expected_graph_rev == 6
        assert dep_intent.subject_kind is None
        assert dep_snap.view_root is None


def test_overflow_dual_limits_readback_contradiction_and_clear_to_empty(tmp_path: Path) -> None:
    layout, storage, locks, fences = _make_store(tmp_path)
    key_items = ScopeKey("obs:01")
    key_bytes = ScopeKey("obs:02")

    # Part A: > 32 items triggers overflow into scope_dir/pages/.
    all_item_txs = [TxId(f"tx-item-{i:03d}") for i in range(45)]
    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key_items))]
    ):
        snap = None
        for idx, tx_id in enumerate(all_item_txs):
            snap = fences.mark_pending_pre_write(
                ScopeTouch(
                    scope_key=key_items,
                    entity_kind="task",
                    subject_id=f"task-{idx:03d}",
                    min_source_rev=idx + 1,
                    op_kind="commit_claim",
                ),
                tx_id=tx_id,
                updated_at=_UTC,
            )
        assert snap is not None
        assert len(snap.pending) <= SCOPE_PENDING_MAX_ITEMS
        encoded_hot_a = len(storage._codec.encode_canonical_bytes({k: v.to_dict() for k, v in snap.pending.items()}))
        assert encoded_hot_a <= SCOPE_PENDING_MAX_BYTES
        assert len(snap.pending) + snap.overflow_count == 45
        assert snap.overflow_count >= 13
        assert snap.overflow_root_ref is not None
        assert (layout.scope_pages_dir(key_items)).is_dir()
        assert not any(layout.blobs_dir.iterdir())
        pages = fences.read_overflow_pages(snap)
        assert len(pages) == snap.overflow_root_ref.page_count
        all_read = fences.iter_pending_intents(snap)
        assert {item.tx_id for item in all_read} == set(all_item_txs)

        # Clearing enough entries compacts back into hot (overflow empty).
        cleared_snap = fences.clear_scope_tx(
            ClearScopeTxRequest(
                scope_key=key_items,
                expected_rev=ExpectedRevision(snap.rev),
                tx_id=TxId("tx-clear-most"),
                clear_tx_ids=tuple(all_item_txs[:35]),
                covered_rev=35,
                updated_at=_UTC,
            ),
            actor=_ACTOR,
        )
        assert cleared_snap.overflow_count == 0
        assert cleared_snap.overflow_root_ref is None
        assert len(cleared_snap.pending) == 10
        assert not cleared_snap.pending_empty

        # Clearing remaining reaches pending_empty == True.
        empty_snap = fences.clear_scope_tx(
            ClearScopeTxRequest(
                scope_key=key_items,
                expected_rev=ExpectedRevision(cleared_snap.rev),
                tx_id=TxId("tx-clear-all"),
                clear_tx_ids=tuple(all_item_txs[35:]),
                covered_rev=45,
                updated_at=_UTC,
            ),
            actor=_ACTOR,
        )
        assert empty_snap.pending_empty is True
        assert empty_snap.covered_rev == 45

    # Part A2: verify the 32-item ceiling independently of the 4096-byte ceiling.
    from qqtools.plugins.qexp.project import scope_fence as sf_mod

    with pytest.raises(FailClosedError, match="32 items"):
        over_32 = {
            f"t-{i:02d}": PendingTxIntent(
                tx_id=TxId(f"t-{i:02d}"),
                entity_kind="task",
                subject_kind=None,
                subject_id="a",
                min_source_rev=1,
                expected_graph_rev=None,
                op_kind="c",
                permanent_delete=False,
                registered_at="2026-12-21T09:10:00Z",
            )
            for i in range(sf_mod.SCOPE_PENDING_MAX_ITEMS + 1)
        }
        ScopeFenceSnapshot(
            rev=Revision(1),
            cell_incarnation=_INC_A,
            schema_version=1,
            project_id=fences._project_id,
            domain="observation",
            scope_key=key_items,
            scope_incarnation=_INC_A,
            covered_rev=0,
            view_root=None,
            view_root_digest=None,
            domain_meta={},
            pending=over_32,
            overflow_root_ref=None,
            overflow_count=0,
            updated_at="2026-12-21T09:10:00Z",
        )

    # Part B: <= 32 items exceeding 4096 encoded bytes also triggers overflow.
    byte_txs = [TxId(f"tx-big-{i:02d}") for i in range(18)]
    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key_bytes))]
    ):
        snap_b = None
        for idx, tx_id in enumerate(byte_txs):
            snap_b = fences.mark_pending_pre_write(
                ScopeTouch(
                    scope_key=key_bytes,
                    entity_kind="submission",
                    subject_id="s" * 200,
                    min_source_rev=idx + 1,
                    op_kind="o" * 100,
                ),
                tx_id=tx_id,
                updated_at=_UTC,
            )
        assert snap_b is not None
        assert len(snap_b.pending) < SCOPE_PENDING_MAX_ITEMS
        assert snap_b.overflow_count > 0
        assert snap_b.overflow_root_ref is not None
        encoded_hot = len(storage._codec.encode_canonical_bytes({k: v.to_dict() for k, v in snap_b.pending.items()}))
        assert encoded_hot <= SCOPE_PENDING_MAX_BYTES
        assert {item.tx_id for item in fences.iter_pending_intents(snap_b)} == set(byte_txs)

    # Part C: overflow_count / overflow_root_ref contradictions fail closed.
    base_kwargs = {
        "rev": Revision(1),
        "cell_incarnation": _INC_A,
        "schema_version": 1,
        "project_id": fences._project_id,
        "domain": "observation",
        "scope_key": key_items,
        "scope_incarnation": _INC_A,
        "covered_rev": 0,
        "view_root": None,
        "view_root_digest": None,
        "domain_meta": {},
        "pending": {},
        "updated_at": "2026-12-21T09:10:00Z",
    }
    with pytest.raises(FailClosedError, match="contradicts"):
        ScopeFenceSnapshot(**base_kwargs, overflow_root_ref=None, overflow_count=3)
    with pytest.raises(FailClosedError, match="contradicts"):
        ScopeFenceSnapshot(
            **base_kwargs,
            overflow_root_ref=ScopeOverflowRoot(page_ref="pages/p000000.x.json", digest=_DIGEST_A, page_count=1),
            overflow_count=0,
        )

    # Corrupt on-disk cell contradiction also fails closed on read.
    bad_key = ScopeKey("obs:03")
    bad_cell = VersionedCasCell(
        layout.scope_dir(bad_key), StagingArea(layout.tmp_dir, "test", "corrupt"), max_bytes=16_384
    )
    bad_payload = {
        "schema_version": 1,
        "project_id": fences._project_id.value,
        "domain": "observation",
        "scope_key": bad_key.value,
        "scope_incarnation": _INC_A.value,
        "covered_rev": 0,
        "view_root": None,
        "view_root_digest": None,
        "domain_meta": {},
        "pending": {},
        "overflow_root_ref": None,
        "overflow_count": 2,
        "updated_at": "2026-12-21T09:10:00Z",
    }
    bad_cell.cas_publish(
        0,
        bad_payload,
        tx_id="tx-corrupt",
        commit_nonce="c" * 32,
        causal_chain_verifier=lambda _h, _t, _n: False,
    )
    with pytest.raises(FailClosedError, match="contradicts"):
        fences.read_scope_fence(bad_key)


def test_non_reentrant_clear_and_rebuild_lock_enforcement(tmp_path: Path) -> None:
    _, _, locks, fences = _make_store(tmp_path)
    key = ScopeKey("ready:standalone")
    clear_req = ClearScopeTxRequest(
        scope_key=key,
        expected_rev=ExpectedRevision(Revision(1)),
        tx_id=TxId("tx-clear"),
        clear_tx_ids=(TxId("tx-seed"),),
        updated_at=_UTC,
    )
    rebuild_req = CommitScopeRebuildRequest(
        scope_key=key,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId("tx-rebuild"),
        covered_rev=1,
        view_root="indexes/ready/standalone/manifest.v1.json",
        view_root_digest=_DIGEST_A,
        updated_at=_UTC,
    )

    # Zero locks held.
    with pytest.raises(LockOrderViolationError):
        fences.commit_scope_rebuild(rebuild_req, actor=_ACTOR)
    with pytest.raises(LockOrderViolationError):
        fences.clear_scope_tx(clear_req, actor=_ACTOR)

    # Only SCHEMA(10, SH) held.
    with locks.shared(locks.schema_key(), create=False):
        with pytest.raises(LockOrderViolationError):
            fences.commit_scope_rebuild(rebuild_req, actor=_ACTOR)
        with pytest.raises(LockOrderViolationError):
            fences.clear_scope_tx(clear_req, actor=_ACTOR)

    # SCHEMA(10, SH) + SCOPE_SHARD(81, SH) (not EX).
    with locks.acquire_specs(
        [
            LockSpec(locks.schema_key(), mode="shared", create=False),
            LockSpec(locks.scope_key(key), mode="shared", create=False),
        ]
    ):
        with pytest.raises(LockOrderViolationError):
            fences.commit_scope_rebuild(rebuild_req, actor=_ACTOR)
        with pytest.raises(LockOrderViolationError):
            fences.clear_scope_tx(clear_req, actor=_ACTOR)

    # Only SCOPE_SHARD(81, EX) without SCHEMA(10, SH).
    with locks.exclusive(locks.scope_key(key)):
        with pytest.raises(LockOrderViolationError):
            fences.commit_scope_rebuild(rebuild_req, actor=_ACTOR)
        with pytest.raises(LockOrderViolationError):
            fences.clear_scope_tx(clear_req, actor=_ACTOR)

    # Valid handoff: 10(SH) + 81(EX) succeeds without re-acquiring locks.
    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key))]
    ):
        seeded = fences.mark_pending_pre_write(
            ScopeTouch(scope_key=key, entity_kind="task", subject_id="t1", min_source_rev=1, op_kind="submit"),
            tx_id=TxId("tx-seed"),
            updated_at=_UTC,
        )
        cleared = fences.clear_scope_tx(clear_req, actor=_ACTOR)
        assert cleared.pending_empty is True
        assert cleared.rev == Revision(seeded.rev.value + 1)

        rebuilt = fences.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=key,
                expected_rev=ExpectedRevision(cleared.rev),
                tx_id=TxId("tx-rebuild-2"),
                covered_rev=3,
                view_root="indexes/ready/standalone/manifest.v3.json",
                view_root_digest=_DIGEST_A,
                updated_at=_UTC,
            ),
            actor=_ACTOR,
        )
        assert rebuilt.covered_rev == 3
        assert rebuilt.covered_rev == rebuilt.rev.value
        assert rebuilt.view_root == "indexes/ready/standalone/manifest.v3.json"

        with pytest.raises(ConflictError):
            fences.clear_scope_tx(clear_req, actor=_ACTOR)


def test_bump_scope_fences_plans_multi_scope_locks_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, locks, fences = _make_store(tmp_path)
    recorded: list[tuple[int, str]] = []
    orig_acquire = locks.acquire_specs

    from contextlib import contextmanager

    @contextmanager
    def _spy(specs):
        ordered = sorted(specs, key=lambda item: item.sort_key)
        recorded.extend((s.key.rank, s.key.canonical_path) for s in ordered)
        with orig_acquire(specs) as acqs:
            yield acqs

    monkeypatch.setattr(locks, "acquire_specs", _spy)

    # Deliberately pass in unsorted order.
    keys = [
        ScopeKey("ready:group.g1"),
        ScopeKey("obs:00"),
        ScopeKey("dep:00"),
        ScopeKey("ready:catalog"),
        ScopeKey("dep:graph"),
    ]
    snaps = fences.bump_scope_fences(
        BumpScopeFencesRequest(
            touches=tuple(
                ScopeTouch(scope_key=k, entity_kind="catalog", subject_id=k.value, min_source_rev=1, op_kind="bump")
                for k in keys
            ),
            tx_id=TxId("tx-bump-multi"),
            updated_at=_UTC,
        ),
        actor=_ACTOR,
    )
    assert [s.scope_key for s in snaps] == keys
    assert [rank for rank, _ in recorded] == [10, 80, 80, 81, 81, 81]
    assert recorded == sorted(recorded)
    assert recorded[1][1].endswith("locks/scopes/dependency/graph.lock")
    assert recorded[2][1].endswith("locks/scopes/ready/catalog.lock")


def test_read_only_guard_zero_writes_and_missing_scopes(tmp_path: Path) -> None:
    layout, _, _, fences = _make_store(tmp_path)
    existing_key = ScopeKey("ready:catalog")
    missing_dynamic = ScopeKey("ready:group.never-created")
    empty_fixed = ScopeKey("obs:0a")

    fences.bump_scope_fences(
        BumpScopeFencesRequest(
            touches=(
                ScopeTouch(
                    scope_key=existing_key,
                    entity_kind="catalog",
                    subject_id="catalog",
                    min_source_rev=3,
                    op_kind="catalog_update",
                    domain_meta_updates={"owner_keys_digest": _DIGEST_A.value},
                ),
            ),
            tx_id=TxId("tx-cat-1"),
            updated_at=_UTC,
        )
    )

    missing_lock_path = layout.scope_lock_file(missing_dynamic)
    assert not missing_lock_path.exists()

    with read_only_guard("test_scope_fence_ro"):
        snap = fences.read_scope_fence(existing_key)
        assert snap is not None
        assert snap.covered_rev == 0
        assert snap.domain_meta["owner_keys_digest"] == _DIGEST_A.value
        assert fences.read_scope_fence(missing_dynamic) is None
        assert fences.read_scope_fence(empty_fixed) is None

        vec = fences.read_scope_vector((missing_dynamic, existing_key, empty_fixed))
        assert vec.get(existing_key) == snap
        assert vec.get(missing_dynamic) is None
        assert vec.get(empty_fixed) is None
        assert list(vec.entries.keys()) == [missing_dynamic, existing_key, empty_fixed]

    assert not missing_lock_path.exists()
    assert not os.path.exists(layout.scope_dir(missing_dynamic))
    assert not os.path.exists(layout.scope_dir(empty_fixed))


def test_duplicate_touches_coalesce_and_conflicts_rejected_without_advance(tmp_path: Path) -> None:
    _, _, locks, fences = _make_store(tmp_path)
    key_a = ScopeKey("ready:group.a")
    key_b = ScopeKey("ready:group.b")
    tx_shared = TxId("tx-dup-1")
    touch_a = ScopeTouch(
        scope_key=key_a,
        entity_kind="task",
        subject_id="task-1",
        min_source_rev=1,
        op_kind="edit_task",
        domain_meta_updates={"group_epoch_digest": _DIGEST_A.value},
    )

    # Identical duplicate touches coalesce into one publication.
    snaps = fences.bump_scope_fences(
        BumpScopeFencesRequest(touches=(touch_a, touch_a), tx_id=tx_shared, updated_at=_UTC)
    )
    assert len(snaps) == 1
    assert snaps[0].rev == Revision(1)

    # Conflicting duplicate touches (permanent_delete differs) fail before advancing any fence.
    conflict_del = ScopeTouch(
        scope_key=key_a,
        entity_kind="task",
        subject_id="task-1",
        min_source_rev=1,
        op_kind="edit_task",
        permanent_delete=True,
        domain_meta_updates={"group_epoch_digest": _DIGEST_A.value},
    )
    touch_b = ScopeTouch(
        scope_key=key_b, entity_kind="task", subject_id="task-2", min_source_rev=1, op_kind="edit_task"
    )
    with pytest.raises(ConflictError) as exc_info:
        fences.bump_scope_fences(
            BumpScopeFencesRequest(
                touches=(touch_b, touch_a, conflict_del), tx_id=TxId("tx-conflict-batch"), updated_at=_UTC
            )
        )
    assert exc_info.value.code == "scope_tx_intent_conflict"
    assert fences.read_scope_fence(key_a).rev == Revision(1)
    assert fences.read_scope_fence(key_b) is None

    # Conflicting domain_meta_updates in batch also fails before advancing any fence.
    conflict_meta = ScopeTouch(
        scope_key=key_a,
        entity_kind="task",
        subject_id="task-1",
        min_source_rev=1,
        op_kind="edit_task",
        domain_meta_updates={"group_epoch_digest": _DIGEST_B.value},
    )
    with pytest.raises(ConflictError):
        fences.bump_scope_fences(
            BumpScopeFencesRequest(touches=(touch_a, conflict_meta), tx_id=TxId("tx-conflict-meta"), updated_at=_UTC)
        )
    assert fences.read_scope_fence(key_a).rev == Revision(1)

    # Idempotent retry on mark_pending_pre_write succeeds without rev advance (even with newer timestamp).
    later_utc = datetime(2026, 12, 21, 9, 20, 0, tzinfo=timezone.utc)
    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key_a))]
    ):
        retried = fences.mark_pending_pre_write(touch_a, tx_id=tx_shared, updated_at=later_utc)
        assert retried == snaps[0]
        with pytest.raises(ConflictError) as exc_info:
            fences.mark_pending_pre_write(conflict_del, tx_id=tx_shared, updated_at=later_utc)
        assert exc_info.value.code == "scope_tx_intent_conflict"
        # Interleaved Tx B advances scope domain_meta to _DIGEST_B; retrying Tx A remains idempotent
        # without restoring stale _DIGEST_A, injecting absent metadata keys, or bumping rev.
        touch_interleaved = ScopeTouch(
            scope_key=key_a,
            entity_kind="task",
            subject_id="task-other",
            min_source_rev=2,
            op_kind="edit_task",
            domain_meta_updates={"group_epoch_digest": _DIGEST_B.value},
        )
        after_b = fences.mark_pending_pre_write(touch_interleaved, tx_id=TxId("tx-interleaved-b"), updated_at=later_utc)
        assert after_b.rev == Revision(2)
        assert after_b.domain_meta["group_epoch_digest"] == _DIGEST_B.value

        retried_after_b = fences.mark_pending_pre_write(touch_a, tx_id=tx_shared, updated_at=later_utc)
        assert retried_after_b == after_b
        assert retried_after_b.domain_meta["group_epoch_digest"] == _DIGEST_B.value

        touch_a_extra_meta = ScopeTouch(
            scope_key=key_a,
            entity_kind="task",
            subject_id="task-1",
            min_source_rev=1,
            op_kind="edit_task",
            domain_meta_updates={"covered_graph_rev": 99},
        )
        retried_extra = fences.mark_pending_pre_write(touch_a_extra_meta, tx_id=tx_shared, updated_at=later_utc)
        assert retried_extra == after_b
        assert "covered_graph_rev" not in retried_extra.domain_meta
        assert fences.read_scope_fence(key_a).rev == Revision(2)

    # Pre-persisted conflict on second scope aborts whole bump_scope_fences before advancing first scope.
    with pytest.raises(ConflictError):
        fences.bump_scope_fences(
            BumpScopeFencesRequest(touches=(touch_b, conflict_del), tx_id=tx_shared, updated_at=_UTC)
        )
    assert fences.read_scope_fence(key_b) is None
    assert fences.read_scope_fence(key_a).rev == Revision(2)

    # Idempotent and conflicting retries against an overflowed tx_id.
    ov_key = ScopeKey("obs:0e")
    ov_txs = [TxId(f"tx-ov-{i:03d}") for i in range(30)]
    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(ov_key))]
    ):
        snap_ov = None
        for idx, tx_id in enumerate(ov_txs):
            snap_ov = fences.mark_pending_pre_write(
                ScopeTouch(
                    scope_key=ov_key, entity_kind="task", subject_id=f"t-{idx}", min_source_rev=idx + 1, op_kind="op"
                ),
                tx_id=tx_id,
                updated_at=_UTC,
            )
        assert snap_ov is not None and snap_ov.overflow_count > 0
        oldest_tx = ov_txs[0]
        assert oldest_tx.value not in snap_ov.pending
        # Advance scope domain_meta on the newest tx, then retry overflowed oldest_tx with stale and extra meta.
        snap_ov = fences.mark_pending_pre_write(
            ScopeTouch(
                scope_key=ov_key,
                entity_kind="task",
                subject_id="t-meta",
                min_source_rev=99,
                op_kind="op",
                domain_meta_updates={"group_epoch_digest": _DIGEST_B.value},
            ),
            tx_id=TxId("tx-ov-meta-b"),
            updated_at=_UTC,
        )
        idem_ov = fences.mark_pending_pre_write(
            ScopeTouch(
                scope_key=ov_key,
                entity_kind="task",
                subject_id="t-0",
                min_source_rev=1,
                op_kind="op",
                domain_meta_updates={"group_epoch_digest": _DIGEST_A.value, "covered_graph_rev": 7},
            ),
            tx_id=oldest_tx,
            updated_at=later_utc,
        )
        assert idem_ov == snap_ov
        with pytest.raises(ConflictError):
            fences.mark_pending_pre_write(
                ScopeTouch(
                    scope_key=ov_key,
                    entity_kind="task",
                    subject_id="t-0",
                    min_source_rev=1,
                    op_kind="op",
                    permanent_delete=True,
                ),
                tx_id=oldest_tx,
                updated_at=later_utc,
            )


def test_rebuild_preserves_unrelated_pending_intents_without_range_clear(tmp_path: Path) -> None:
    assert not hasattr(CommitScopeRebuildRequest, "clear_superseded_up_to_rev")
    _, _, locks, fences = _make_store(tmp_path)
    key = ScopeKey("ready:group.hetero")
    tx_task = TxId("tx-task-low")
    tx_group = TxId("tx-group-mid")
    tx_dep = TxId("tx-dep-high")

    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key))]
    ):
        fences.mark_pending_pre_write(
            ScopeTouch(scope_key=key, entity_kind="task", subject_id="t-1", min_source_rev=1, op_kind="submit"),
            tx_id=tx_task,
            updated_at=_UTC,
        )
        fences.mark_pending_pre_write(
            ScopeTouch(scope_key=key, entity_kind="group", subject_id="g-1", min_source_rev=5, op_kind="update_group"),
            tx_id=tx_group,
            updated_at=_UTC,
        )
        snap = fences.mark_pending_pre_write(
            ScopeTouch(
                scope_key=key, entity_kind="dependency", subject_id="graph", min_source_rev=100, op_kind="edit_dep"
            ),
            tx_id=tx_dep,
            updated_at=_UTC,
        )
        rebuilt = fences.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=key,
                expected_rev=ExpectedRevision(snap.rev),
                tx_id=TxId("tx-rebuild-explicit"),
                covered_rev=snap.rev.value + 1,
                view_root="indexes/ready/group/manifest.v4.json",
                view_root_digest=_DIGEST_A,
                clear_tx_ids=(tx_group,),
                updated_at=_UTC,
            ),
            actor=_ACTOR,
        )
        assert set(rebuilt.pending.keys()) == {tx_task.value, tx_dep.value}
        assert rebuilt.covered_rev == rebuilt.rev.value


def test_covered_rev_bounds_and_regression_enforcement(tmp_path: Path) -> None:
    layout, _, locks, fences = _make_store(tmp_path)
    key = ScopeKey("ready:group.bounds")

    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key))]
    ):
        with pytest.raises(ValidationError) as exc_info:
            fences.commit_scope_rebuild(
                CommitScopeRebuildRequest(
                    scope_key=key,
                    expected_rev=ExpectedRevision(Revision(0)),
                    tx_id=TxId("tx-future-0"),
                    covered_rev=2,
                    updated_at=_UTC,
                )
            )
        assert exc_info.value.code == "covered_rev_out_of_range"

        snap1 = fences.mark_pending_pre_write(
            ScopeTouch(scope_key=key, entity_kind="task", subject_id="t1", min_source_rev=1, op_kind="submit"),
            tx_id=TxId("tx-1"),
            updated_at=_UTC,
        )
        with pytest.raises(ValidationError) as exc_info:
            fences.clear_scope_tx(
                ClearScopeTxRequest(
                    scope_key=key,
                    expected_rev=ExpectedRevision(snap1.rev),
                    tx_id=TxId("tx-clear-future"),
                    clear_tx_ids=(TxId("tx-1"),),
                    covered_rev=3,
                    updated_at=_UTC,
                )
            )
        assert exc_info.value.code == "covered_rev_out_of_range"

        snap2 = fences.clear_scope_tx(
            ClearScopeTxRequest(
                scope_key=key,
                expected_rev=ExpectedRevision(snap1.rev),
                tx_id=TxId("tx-clear-ok"),
                clear_tx_ids=(TxId("tx-1"),),
                covered_rev=2,
                updated_at=_UTC,
            )
        )
        assert snap2.covered_rev == snap2.rev.value == 2

        with pytest.raises(ValidationError) as exc_info:
            fences.clear_scope_tx(
                ClearScopeTxRequest(
                    scope_key=key,
                    expected_rev=ExpectedRevision(snap2.rev),
                    tx_id=TxId("tx-clear-reg"),
                    clear_tx_ids=(),
                    covered_rev=1,
                    updated_at=_UTC,
                )
            )
        assert exc_info.value.code == "covered_rev_regression"

        with pytest.raises(ValidationError) as exc_info:
            fences.commit_scope_rebuild(
                CommitScopeRebuildRequest(
                    scope_key=key,
                    expected_rev=ExpectedRevision(snap2.rev),
                    tx_id=TxId("tx-rebuild-reg"),
                    covered_rev=1,
                    updated_at=_UTC,
                )
            )
        assert exc_info.value.code == "covered_rev_regression"

    # Corrupt on-disk cell with covered_rev > rev fails closed.
    bad_key = ScopeKey("obs:04")
    bad_cell = VersionedCasCell(
        layout.scope_dir(bad_key), StagingArea(layout.tmp_dir, "test", "bad-cov"), max_bytes=16_384
    )
    bad_cell.cas_publish(
        0,
        {
            "schema_version": 1,
            "project_id": fences._project_id.value,
            "domain": "observation",
            "scope_key": bad_key.value,
            "scope_incarnation": _INC_A.value,
            "covered_rev": 5,
            "view_root": None,
            "view_root_digest": None,
            "domain_meta": {},
            "pending": {},
            "overflow_root_ref": None,
            "overflow_count": 0,
            "updated_at": "2026-12-21T09:10:00Z",
        },
        tx_id="tx-bad-cov",
        commit_nonce="d" * 32,
        causal_chain_verifier=lambda _h, _t, _n: False,
    )
    with pytest.raises(FailClosedError, match="covered_rev"):
        fences.read_scope_fence(bad_key)


def test_overflow_filenames_safe_for_dot_dot_and_trailing_dot_tx_ids(tmp_path: Path) -> None:
    layout, _, locks, fences = _make_store(tmp_path)
    key = ScopeKey("obs:0c")
    special_txs = [
        TxId("tx..retry..01"),
        TxId("tx..retry..02"),
        TxId("a" * 23 + "."),
        TxId("b" * 23 + "."),
        *(TxId(f"tx..pad..{i:03d}.") for i in range(25)),
    ]
    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key))]
    ):
        snap = None
        for idx, tx_id in enumerate(special_txs):
            snap = fences.mark_pending_pre_write(
                ScopeTouch(
                    scope_key=key, entity_kind="task", subject_id=f"s-{idx}", min_source_rev=idx + 1, op_kind="op"
                ),
                tx_id=tx_id,
                updated_at=_UTC,
            )
    assert snap is not None and snap.overflow_root_ref is not None
    assert snap.overflow_root_ref.page_count >= 2
    for path in layout.scope_pages_dir(key).iterdir():
        assert ".." not in path.name
        assert not path.name.removesuffix(".json").endswith(".")
        assert "retry" not in path.name
    assert {item.tx_id for item in fences.iter_pending_intents(snap)} == set(special_txs)
    assert len(fences.read_overflow_pages(snap)) == snap.overflow_root_ref.page_count


def test_mutation_fence_blocks_bump_before_lock_creation(tmp_path: Path) -> None:
    layout, _, _, fences = _make_store(tmp_path)
    fenced_key = ScopeKey("ready:group.fenced")
    staging_before = set(layout.tmp_dir.iterdir()) if layout.tmp_dir.exists() else set()

    def _deny() -> None:
        raise RuntimeError("mutation denied by fence")

    fence = MutationFence(root=layout.shared_root, before_write=_deny)
    with pytest.raises(MutationFenceError, match="mutation denied"):
        fences.bump_scope_fences(
            BumpScopeFencesRequest(
                touches=(
                    ScopeTouch(
                        scope_key=fenced_key, entity_kind="task", subject_id="t1", min_source_rev=1, op_kind="op"
                    ),
                ),
                tx_id=TxId("tx-fenced-1"),
                updated_at=_UTC,
            ),
            mutation_fence=fence,
        )

    assert not layout.scope_lock_file(fenced_key).exists()
    assert not os.path.exists(layout.scope_dir(fenced_key))
    assert not os.path.exists(layout.scope_pages_dir(fenced_key))
    staging_after = set(layout.tmp_dir.iterdir()) if layout.tmp_dir.exists() else set()
    assert staging_after == staging_before


def test_overflow_delta_append_and_hot_only_clear_avoid_rewrites(tmp_path: Path) -> None:
    layout, _, locks, fences = _make_store(tmp_path)
    key = ScopeKey("obs:0d")
    tx_ids = [TxId(f"tx-delta-{i:03d}") for i in range(45)]
    pages_dir = layout.scope_pages_dir(key)

    with locks.acquire_specs(
        [LockSpec(locks.schema_key(), mode="shared", create=False), LockSpec(locks.scope_key(key))]
    ):
        snap = None
        for idx, tx_id in enumerate(tx_ids):
            snap = fences.mark_pending_pre_write(
                ScopeTouch(
                    scope_key=key, entity_kind="task", subject_id=f"d-{idx:03d}", min_source_rev=idx + 1, op_kind="op"
                ),
                tx_id=tx_id,
                updated_at=_UTC,
            )
        assert snap is not None and snap.overflow_root_ref is not None
        assert snap.overflow_root_ref.page_count >= 2
        before_stats = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in pages_dir.iterdir()}

        # Appending one more overflowing item writes only one delta page and leaves prior pages untouched.
        extra_tx = TxId("tx-delta-extra")
        snap2 = fences.mark_pending_pre_write(
            ScopeTouch(scope_key=key, entity_kind="task", subject_id="d-extra", min_source_rev=46, op_kind="op"),
            tx_id=extra_tx,
            updated_at=_UTC,
        )
        after_stats = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in pages_dir.iterdir()}
        for name, stat_pair in before_stats.items():
            assert after_stats[name] == stat_pair
        assert len(after_stats) == len(before_stats) + 1
        assert snap2.overflow_root_ref is not None
        assert snap2.overflow_root_ref.page_count == snap.overflow_root_ref.page_count + 1
        assert snap2.overflow_count == snap.overflow_count + 1
        assert len(fences.iter_pending_intents(snap2)) == 46

        # Clearing a hot-only tx_id leaves overflow pages and overflow_root_ref untouched.
        hot_tx = TxId(next(iter(snap2.pending)))
        snap3 = fences.clear_scope_tx(
            ClearScopeTxRequest(
                scope_key=key,
                expected_rev=ExpectedRevision(snap2.rev),
                tx_id=TxId("tx-clear-hot"),
                clear_tx_ids=(hot_tx,),
                updated_at=_UTC,
            )
        )
        assert snap3.overflow_root_ref == snap2.overflow_root_ref
        assert snap3.overflow_count == snap2.overflow_count
        assert {p.name for p in pages_dir.iterdir()} == set(after_stats)

        # Clearing overflow items repacks cleanly until empty.
        overflow_only = [tx_id for tx_id in (*tx_ids, extra_tx) if tx_id != hot_tx]
        snap4 = fences.clear_scope_tx(
            ClearScopeTxRequest(
                scope_key=key,
                expected_rev=ExpectedRevision(snap3.rev),
                tx_id=TxId("tx-clear-ov"),
                clear_tx_ids=tuple(overflow_only[:30]),
                updated_at=_UTC,
            )
        )
        assert snap4.overflow_count == 0
        assert snap4.overflow_root_ref is None
        assert len(snap4.pending) == 15


def test_read_scope_vector_pre_held_lock_ordering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, locks, fences = _make_store(tmp_path)
    dep_key = ScopeKey("dep:graph")
    obs_key = ScopeKey("obs:01")
    key_a = ScopeKey("ready:group.a")
    key_z = ScopeKey("ready:group.z")

    fences.bump_scope_fences(
        BumpScopeFencesRequest(
            touches=tuple(
                ScopeTouch(scope_key=k, entity_kind="catalog", subject_id=k.value, min_source_rev=1, op_kind="seed")
                for k in (dep_key, obs_key, key_a, key_z)
            ),
            tx_id=TxId("tx-seed-vec"),
            updated_at=_UTC,
        )
    )

    # (a) Fully pre-held vector works in arbitrary input order.
    with locks.acquire_specs(
        [
            LockSpec(locks.schema_key(), mode="shared", create=False),
            LockSpec(locks.scope_key(dep_key), mode="shared", create=False),
            LockSpec(locks.scope_key(obs_key), mode="shared", create=False),
        ]
    ):
        vec = fences.read_scope_vector((obs_key, dep_key))
        assert vec.get(obs_key) is not None and vec.get(dep_key) is not None
        assert list(vec.entries.keys()) == [obs_key, dep_key]

    # (b) Legal additional higher-rank/later scope succeeds.
    with locks.acquire_specs(
        [
            LockSpec(locks.schema_key(), mode="shared", create=False),
            LockSpec(locks.scope_key(key_a), mode="shared", create=False),
        ]
    ):
        vec_b = fences.read_scope_vector((key_a, key_z))
        assert vec_b.get(key_a) is not None and vec_b.get(key_z) is not None

    # Track _read_cell calls to prove zero partial reads occur on illegal lock inversions.
    read_calls: list[ScopeKey] = []
    orig_read_cell = fences._read_cell

    def _spy_read_cell(scope_key: ScopeKey, *, ensure_durable: bool):
        read_calls.append(scope_key)
        return orig_read_cell(scope_key, ensure_durable=ensure_durable)

    monkeypatch.setattr(fences, "_read_cell", _spy_read_cell)

    # (c) Illegal earlier scope raises LockOrderViolationError before any partial read.
    with locks.acquire_specs(
        [
            LockSpec(locks.schema_key(), mode="shared", create=False),
            LockSpec(locks.scope_key(key_z), mode="shared", create=False),
        ]
    ):
        with pytest.raises(LockOrderViolationError):
            fences.read_scope_vector((key_z, key_a))
    assert read_calls == []

    # (d) Missing SCHEMA(10) while holding a SCOPE_SHARD(81) also raises before any read.
    with locks.shared(locks.scope_key(key_a), create=False):
        with pytest.raises(LockOrderViolationError):
            fences.read_scope_vector((key_a,))
    assert read_calls == []
