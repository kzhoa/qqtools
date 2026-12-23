"""Integration tests for ``qexp_v2.project.tx`` (``ProjectTx`` and ``TxCommitResult``)."""

from __future__ import annotations

import os
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    GroupName,
    Incarnation,
    MachineName,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TxId,
    TxSubjectKind,
    VerifiedActor,
    effective_capabilities,
)
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS, MountQualificationRecord, ProjectConfigStore
from qqtools.plugins.qexp.project.events import DomainEvent, GroupUpdatedEvent, ProjectReasonCode, project_reason
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import TASK_MAX_BYTES, ProjectLayout
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore, ScopeTouch
from qqtools.plugins.qexp.project.tx import ProjectTx, TxCommitResult
from qqtools.plugins.qexp.storage import (
    CausalVerificationIndeterminateError,
    CellDurabilityError,
    CellReadEmpty,
    CellReadIndeterminate,
    CellReadPresent,
    CellSnapshot,
    DurableStore,
    LockOrderViolationError,
    MutationFence,
    MutationFenceError,
    StagingArea,
    VersionedCasCell,
    assert_lock_stack_empty,
    observe_lock_contention,
)

_UTC = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
_UTC_LATER = datetime(2026, 12, 21, 10, 0, 5, tzinfo=timezone.utc)
_UTC_OLDER = datetime(2026, 12, 21, 9, 59, 50, tzinfo=timezone.utc)
_PROJECT_ID = ProjectId("proj-tx-test")
_TASK_ID = TaskId("0123456789ab")
_GROUP = GroupName("alpha")
_MACHINE = MachineName("gpu-01")
_SCOPE_GROUP = ScopeKey("ready:group.alpha")
_SCOPE_OBS = ScopeKey("obs:00")
_DIGEST = Digest("a" * 64)


def _actor(principal: PrincipalKind = PrincipalKind.LIVE_AGENT) -> VerifiedActor:
    return VerifiedActor(
        principal=principal,
        capabilities=effective_capabilities(principal),
        machine_name=_MACHINE,
        runtime_id=RuntimeId("a" * 64) if principal is PrincipalKind.LIVE_AGENT else None,
        executor_epoch=Epoch(1) if principal is PrincipalKind.LIVE_AGENT else None,
        registration_generation=Incarnation("reg-gen-1") if principal is PrincipalKind.LIVE_AGENT else None,
    )


def _event(tx_id: TxId, rev: int) -> GroupUpdatedEvent:
    return GroupUpdatedEvent(
        group_name=_GROUP,
        group_rev=Revision(rev),
        group_epoch_digest=_DIGEST,
        tx_id=tx_id,
    )


def _touch(
    scope_key: ScopeKey = _SCOPE_GROUP,
    *,
    min_source_rev: int = 1,
    op_kind: str = "task_upsert",
) -> ScopeTouch:
    return ScopeTouch(
        scope_key=scope_key,
        entity_kind="task",
        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
        subject_id=_TASK_ID.value,
        min_source_rev=min_source_rev,
        op_kind=op_kind,
    )


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager, *, fail: bool = False) -> None:
        self._locks = locks
        self._fail = fail
        self.calls: list[tuple[DomainEvent, ...]] = []
        self.lock_stacks: list[tuple[Any, ...]] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        held = self._locks.held_locks()
        self.lock_stacks.append(held)
        self._locks.assert_stack_empty()
        assert_lock_stack_empty()
        self.calls.append(events)
        if self._fail:
            raise RuntimeError("sink boom")


def _install_class_a_cert(layout: ProjectLayout, storage: DurableStore, locks: ProjectLockManager) -> None:
    config_store = ProjectConfigStore(layout, storage=storage, locks=locks)
    record = MountQualificationRecord(
        qualified=True,
        qualification_mode="two_endpoint",
        class_a_qualified=True,
        canonical_shared_root=os.fspath(layout.shared_root),
        qualified_at="2026-12-21T09:50:00Z",
        endpoints=("host-a", "host-b"),
        report_digest=Digest("b" * 64),
        checks=tuple((name, True) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
    )
    config_store.write_mount_qualification(record)


def _setup(
    tmp_path: Path,
    *,
    require_class_a: bool = False,
    sink_fail: bool = False,
) -> tuple[
    ProjectLayout, DurableStore, ProjectLockManager, ScopeFenceStore, _RecordingSink, ProjectTx, VersionedCasCell
]:
    storage = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    initialize_shared_root(root, storage=storage, project_id=_PROJECT_ID, created_at=_UTC)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    scope_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=storage, locks=locks)
    sink = _RecordingSink(locks, fail=sink_fail)
    tx_engine = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        scope_fences=scope_fences,
        projection_sink=sink,
        require_class_a_for_multiwriter=require_class_a,
    )
    staging = StagingArea(layout.tmp_dir, "a" * 64, "gen-1")
    cell = VersionedCasCell(
        layout.task_dir(_TASK_ID),
        staging,
        max_bytes=TASK_MAX_BYTES,
        lock_key=locks.task_key(_TASK_ID),
    )
    return layout, storage, locks, scope_fences, sink, tx_engine, cell


def test_won_initial_and_update_pre_writes_scope_calls_sink_unlocked_and_monotonic_hint(tmp_path: Path) -> None:
    layout, storage, locks, scope_fences, sink, tx_engine, cell = _setup(tmp_path)
    order: list[str] = []

    tx1 = TxId("tx-init-1")

    def _pre_commit_1() -> None:
        fence = scope_fences.read_scope_fence(_SCOPE_GROUP)
        assert fence is not None
        assert tx1.value in fence.pending
        assert isinstance(cell.read_latest(), CellReadEmpty)
        assert not (layout.task_dir(_TASK_ID) / "v0000000001.json").exists()
        order.append("pre_commit_1")

    res1 = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=1), _touch(min_source_rev=1)),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx1,
        build_payload=lambda snap: (
            {"rev_seen": 0 if snap is None else snap.rev, "step": 1},
            (_event(tx1, 1),),
        ),
        pre_commit_writes=_pre_commit_1,
        actor=_actor(),
        updated_at=_UTC,
    )

    assert res1.outcome == "won"
    assert res1.value is not None and res1.value.rev == 1
    assert res1.value.payload["rev_seen"] == 0
    assert res1.proof is not None and res1.proof.rev == 1
    assert res1.winner_rev == Revision(1)
    assert res1.winner_tx_id == tx1
    assert order == ["pre_commit_1"]
    assert sink.lock_stacks == [()]
    assert len(sink.calls) == 1
    assert sink.calls[0] == (_event(tx1, 1),)
    locks.assert_stack_empty()

    hint1 = storage.read_json_limited(layout.activity_hint_file, max_bytes=4096, record_type="activity_hint")
    assert hint1["tx_id"] == tx1.value
    assert hint1["hint_seq"] == 1

    # Update rev 1 -> 2 advances hint monotonically.
    tx2 = TxId("tx-upd-2")
    res2 = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=2),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(1)),
        tx_id=tx2,
        build_payload=lambda snap: (
            {"rev_seen": -1 if snap is None else snap.rev, "step": 2},
            (_event(tx2, 2),),
        ),
        actor=_actor(),
        updated_at=_UTC_LATER,
    )

    assert res2.outcome == "won"
    assert res2.value is not None and res2.value.rev == 2
    assert res2.value.payload["rev_seen"] == 1
    assert sink.lock_stacks == [(), ()]
    hint2 = storage.read_json_limited(layout.activity_hint_file, max_bytes=4096, record_type="activity_hint")
    assert hint2["tx_id"] == tx2.value
    assert hint2["hint_seq"] == 2

    # Older timestamp does not regress activity.json.
    tx3 = TxId("tx-upd-3")
    res3 = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=3),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(2)),
        tx_id=tx3,
        build_payload=lambda _snap: ({"step": 3}, (_event(tx3, 3),)),
        actor=_actor(),
        updated_at=_UTC_OLDER,
    )
    assert res3.outcome == "won"
    hint3 = storage.read_json_limited(layout.activity_hint_file, max_bytes=4096, record_type="activity_hint")
    assert hint3["tx_id"] == tx2.value
    assert hint3["hint_seq"] == 2


def test_lost_stale_expected_rev_and_concurrent_cas_race(tmp_path: Path) -> None:
    layout, storage, locks, scope_fences, sink, tx_engine, cell = _setup(tmp_path)

    tx1 = TxId("tx-seed-1")
    won = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=1),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx1,
        build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
        updated_at=_UTC,
    )
    assert won.outcome == "won"
    hint_before = storage.read_json_limited(layout.activity_hint_file, max_bytes=4096, record_type="activity_hint")
    sink_calls_before = len(sink.calls)

    # Pre-CAS stale expected_rev writes zero ScopeFence entries for _SCOPE_OBS and skips sink/hint.
    tx_stale = TxId("tx-stale-0")
    lost_stale = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(scope_key=_SCOPE_OBS, min_source_rev=1),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx_stale,
        build_payload=lambda _snap: ({"step": 99}, (_event(tx_stale, 99),)),
        updated_at=_UTC_LATER,
    )
    assert lost_stale.outcome == "lost"
    assert lost_stale.value is None
    assert lost_stale.winner_rev == Revision(1)
    assert lost_stale.winner_tx_id == tx1
    assert scope_fences.read_scope_fence(_SCOPE_OBS) is None
    assert len(sink.calls) == sink_calls_before
    hint_after_stale = storage.read_json_limited(layout.activity_hint_file, max_bytes=4096, record_type="activity_hint")
    assert hint_after_stale == hint_before

    # True concurrent CAS race during pre_commit_writes (simulating another writer winning v2 via unlocked cell).
    tx_loser = TxId("tx-race-loser")
    tx_winner = TxId("tx-race-winner")
    racer_staging = StagingArea(layout.tmp_dir, "b" * 64, "gen-racer")
    racer_cell = VersionedCasCell(layout.task_dir(_TASK_ID), racer_staging, max_bytes=TASK_MAX_BYTES)

    def _inject_competing_publish() -> None:
        outcome = racer_cell.cas_publish(
            1,
            {"step": 2, "writer": "racer"},
            tx_id=tx_winner.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda h, _tx, n: racer_cell.verify_hash_chain_membership(h, 2, n),
        )
        assert outcome.__class__.__name__ == "Won"

    lost_race = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=2),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(1)),
        tx_id=tx_loser,
        build_payload=lambda _snap: ({"step": 2, "writer": "loser"}, (_event(tx_loser, 2),)),
        pre_commit_writes=_inject_competing_publish,
        updated_at=_UTC_LATER,
    )
    assert lost_race.outcome == "lost"
    assert lost_race.value is None
    assert lost_race.winner_rev == Revision(2)
    assert lost_race.winner_tx_id == tx_winner
    assert len(sink.calls) == sink_calls_before
    hint_after_race = storage.read_json_limited(layout.activity_hint_file, max_bytes=4096, record_type="activity_hint")
    assert hint_after_race == hint_before
    locks.assert_stack_empty()


def test_unknown_causal_verification_indeterminate_preserves_candidate_and_skips_sink(tmp_path: Path) -> None:
    layout, storage, locks, _scope_fences, sink, tx_engine, cell = _setup(tmp_path)
    tx1 = TxId("tx-seed-1")
    tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=1),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx1,
        build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
        updated_at=_UTC,
    )
    # Compact-style setup: publish v2 and v3 while racing tx tries to publish v2.
    racer_staging = StagingArea(layout.tmp_dir, "c" * 64, "gen-racer")
    racer_cell = VersionedCasCell(layout.task_dir(_TASK_ID), racer_staging, max_bytes=TASK_MAX_BYTES)
    # Seed v2 -> v3 inside pre_commit_writes AFTER removing v2 would be unsafe; instead seed v3 directly via cell,
    # Wait: use a fresh cell where pre_commit_writes removes v2 after linking v3? No, simply advance head to v3 after
    # copying a v2 candidate file into place so cas_publish hits EEXIST with head.rev == 3 > target_rev == 2.
    sink_calls_before = len(sink.calls)
    tx_unknown = TxId("tx-causal-unk")
    candidate_v2 = layout.task_dir(_TASK_ID) / "v0000000002.json"

    def _advance_head_to_v3() -> None:
        win_2 = racer_cell.cas_publish(
            1,
            {"step": 2, "writer": "racer"},
            tx_id="tx-racer-2",
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda h, _tx, n: racer_cell.verify_hash_chain_membership(h, 2, n),
        )
        win_3 = racer_cell.cas_publish(
            2,
            {"step": 3, "writer": "racer"},
            tx_id="tx-racer-3",
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda h, _tx, n: racer_cell.verify_hash_chain_membership(h, 3, n),
        )
        assert win_2.__class__.__name__ == "Won"
        assert win_3.__class__.__name__ == "Won"
        # Drop v2 so our os.link(v2) succeeds and head_rev (3) > target_rev (2), exercising causal_chain_verifier!
        os.unlink(candidate_v2)

    def _indeterminate_verifier(_head_rev: int, _tx_id: str, _nonce: str) -> bool:
        raise CausalVerificationIndeterminateError("simulated EIO on decisions cold archive")

    res = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=2),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(1)),
        tx_id=tx_unknown,
        build_payload=lambda _snap: ({"step": 2, "writer": "candidate"}, (_event(tx_unknown, 2),)),
        pre_commit_writes=_advance_head_to_v3,
        causal_chain_verifier=_indeterminate_verifier,
        updated_at=_UTC_LATER,
    )

    assert res.outcome == "unknown"
    assert res.value is None
    assert res.unknown_reason == project_reason(ProjectReasonCode.CAUSAL_VERIFICATION_INDETERMINATE)
    # Candidate v2 MUST NOT be unlinked when causal verification is indeterminate!
    assert candidate_v2.exists()
    assert len(sink.calls) == sink_calls_before
    locks.assert_stack_empty()


def test_unknown_durability_failure_on_read_and_on_dir_fsync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout, _storage, locks, scope_fences, sink, tx_engine, cell = _setup(tmp_path)
    tx1 = TxId("tx-dur-1")
    won = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=1),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx1,
        build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
        updated_at=_UTC,
    )
    assert won.outcome == "won"
    sink_calls_before = len(sink.calls)

    # Case A: read_latest(ensure_durable=True) encounters durability failure -> DURABILITY_UNKNOWN.
    from qqtools.plugins.qexp.storage import cas_cell as cas_cell_mod

    real_ensure_durable = cas_cell_mod.ensure_file_and_parent_durable

    def _fail_ensure_durable(path: Path, **kwargs: Any) -> os.stat_result:
        if path.parent == layout.task_dir(_TASK_ID):
            raise CellDurabilityError(f"fsync failed: {path}")
        return real_ensure_durable(path, **kwargs)

    monkeypatch.setattr(cas_cell_mod, "ensure_file_and_parent_durable", _fail_ensure_durable)
    res_read = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(scope_key=_SCOPE_OBS, min_source_rev=2),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(1)),
        tx_id=TxId("tx-dur-read-fail"),
        build_payload=lambda _snap: ({"step": 2}, (_event(TxId("tx-dur-read-fail"), 2),)),
        updated_at=_UTC_LATER,
    )
    assert res_read.outcome == "unknown"
    assert res_read.value is None
    assert res_read.unknown_reason == project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
    assert scope_fences.read_scope_fence(_SCOPE_OBS) is None
    assert len(sink.calls) == sink_calls_before
    monkeypatch.setattr(cas_cell_mod, "ensure_file_and_parent_durable", real_ensure_durable)

    # Case B: post-link fsync_directory fails -> DURABILITY_UNKNOWN and v2 stays on disk.
    real_fsync_dir = cas_cell_mod.fsync_directory

    def _fail_task_fsync(path: Path) -> None:
        if path == layout.task_dir(_TASK_ID):
            raise OSError(5, "simulated EIO on cell dir fsync")
        real_fsync_dir(path)

    monkeypatch.setattr(cas_cell_mod, "fsync_directory", _fail_task_fsync)
    res_publish = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=2),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(1)),
        tx_id=TxId("tx-dur-pub-fail"),
        build_payload=lambda _snap: ({"step": 2}, (_event(TxId("tx-dur-pub-fail"), 2),)),
        updated_at=_UTC_LATER,
    )
    assert res_publish.outcome == "unknown"
    assert res_publish.value is None
    assert res_publish.unknown_reason == project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
    assert (layout.task_dir(_TASK_ID) / "v0000000002.json").exists()
    assert len(sink.calls) == sink_calls_before
    locks.assert_stack_empty()


def test_crash_after_pre_write_scope_fence_persists_pending_and_releases_locks(tmp_path: Path) -> None:
    _layout, _storage, locks, scope_fences, sink, tx_engine, cell = _setup(tmp_path)
    tx_crash = TxId("tx-crash-mid")

    def _crash() -> None:
        raise RuntimeError("simulated crash during pre_commit_writes")

    with pytest.raises(RuntimeError, match="simulated crash"):
        tx_engine.run_cell_tx(
            locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
            scope_touches=(_touch(min_source_rev=1),),
            cell=cell,
            expected_rev=ExpectedRevision(Revision(0)),
            tx_id=tx_crash,
            build_payload=lambda _snap: ({"step": 1}, (_event(tx_crash, 1),)),
            pre_commit_writes=_crash,
            updated_at=_UTC,
        )

    locks.assert_stack_empty()
    assert_lock_stack_empty()
    fence = scope_fences.read_scope_fence(_SCOPE_GROUP)
    assert fence is not None
    assert tx_crash.value in fence.pending
    assert fence.pending[tx_crash.value].subject_id == _TASK_ID.value
    assert sink.calls == []


def test_projection_sink_failure_is_logged_and_preserves_won_truth(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    layout, storage, locks, _scope_fences, sink, tx_engine, cell = _setup(tmp_path, sink_fail=True)
    tx1 = TxId("tx-sink-err")

    with caplog.at_level("ERROR"):
        res = tx_engine.run_cell_tx(
            locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
            scope_touches=(_touch(min_source_rev=1),),
            cell=cell,
            expected_rev=ExpectedRevision(Revision(0)),
            tx_id=tx1,
            build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
            updated_at=_UTC,
        )

    assert res.outcome == "won"
    assert res.value is not None and res.value.rev == 1
    assert isinstance(cell.read_latest(), CellReadPresent)
    assert len(sink.calls) == 1
    assert "ProjectionSink failed" in caplog.text
    hint = storage.read_json_limited(layout.activity_hint_file, max_bytes=4096, record_type="activity_hint")
    assert hint["tx_id"] == tx1.value
    locks.assert_stack_empty()


def test_mutation_fence_denies_before_creating_dynamic_locks_or_advancing_state(tmp_path: Path) -> None:
    layout, _storage, locks, scope_fences, sink, tx_engine, cell = _setup(tmp_path)
    dynamic_task_lock = layout.task_lock_file(_TASK_ID)
    dynamic_scope_lock = layout.scope_lock_file(_SCOPE_GROUP)
    assert not dynamic_task_lock.exists()
    assert not dynamic_scope_lock.exists()

    def _deny() -> None:
        raise MutationFenceError("stale epoch fence")

    fence = MutationFence(root=layout.shared_root, before_write=_deny)
    with pytest.raises(MutationFenceError, match="stale epoch fence"):
        tx_engine.run_cell_tx(
            locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
            scope_touches=(_touch(min_source_rev=1),),
            cell=cell,
            expected_rev=ExpectedRevision(Revision(0)),
            tx_id=TxId("tx-fenced"),
            build_payload=lambda _snap: ({"step": 1}, (_event(TxId("tx-fenced"), 1),)),
            mutation_fence=fence,
            updated_at=_UTC,
        )

    assert not dynamic_task_lock.exists()
    assert not dynamic_scope_lock.exists()
    assert scope_fences.read_scope_fence(_SCOPE_GROUP) is None
    assert not (layout.task_dir(_TASK_ID) / "v0000000001.json").exists()
    assert sink.calls == []
    locks.assert_stack_empty()


def test_require_class_a_rejects_unqualified_and_succeeds_after_cert(tmp_path: Path) -> None:
    layout, storage, locks, scope_fences, sink, tx_engine, cell = _setup(tmp_path, require_class_a=True)
    tx1 = TxId("tx-class-a")

    with pytest.raises(FailClosedError) as exc_info:
        tx_engine.run_cell_tx(
            locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
            scope_touches=(_touch(min_source_rev=1),),
            cell=cell,
            expected_rev=ExpectedRevision(Revision(0)),
            tx_id=tx1,
            build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
            updated_at=_UTC,
        )
    assert exc_info.value.code == "mount_unqualified"
    assert not layout.task_lock_file(_TASK_ID).exists()
    assert scope_fences.read_scope_fence(_SCOPE_GROUP) is None
    assert sink.calls == []
    locks.assert_stack_empty()

    _install_class_a_cert(layout, storage, locks)

    res = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=1),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx1,
        build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
        updated_at=_UTC,
    )
    assert res.outcome == "won"
    assert res.value is not None and res.value.rev == 1
    assert len(sink.calls) == 1
    locks.assert_stack_empty()


def test_run_locked_tx_ordering_scope_fence_post_lock_sink_and_schema_ex_override(tmp_path: Path) -> None:
    layout, _storage, locks, scope_fences, sink, tx_engine, _cell = _setup(tmp_path)
    tx1 = TxId("tx-locked-1")
    observed_modes: list[tuple[int, str, str]] = []

    def _action() -> tuple[str, tuple[DomainEvent, ...]]:
        for key, mode in locks.held_locks():
            observed_modes.append((key.rank, key.canonical_path, mode))
        # ScopeFence must already be pre-written before action runs.
        fence = scope_fences.read_scope_fence(_SCOPE_GROUP)
        assert fence is not None and tx1.value in fence.pending
        return "done", (_event(tx1, 1),)

    # Deliberately pass unsorted locks plus SCHEMA(10, EX).
    res = tx_engine.run_locked_tx(
        locks=(
            LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),
            LockSpec(locks.schema_key(), mode="exclusive", create=False),
            LockSpec(locks.group_key(_GROUP), mode="exclusive"),
        ),
        scope_touches=(_touch(min_source_rev=1),),
        tx_id=tx1,
        action=_action,
        actor=_actor(),
        updated_at=_UTC,
    )

    assert res.outcome == "won"
    assert res.value == "done"
    assert [entry[0] for entry in observed_modes] == [10, 40, 50, 81]
    assert observed_modes[0][2] == "exclusive"
    assert sink.lock_stacks == [()]
    assert len(sink.calls) == 1

    # Conflicting duplicate scope_touches fail upfront before acquiring locks.
    with pytest.raises(ConflictError, match="Conflicting duplicate ScopeTouch"):
        tx_engine.run_locked_tx(
            locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
            scope_touches=(_touch(min_source_rev=1), _touch(min_source_rev=2)),
            tx_id=TxId("tx-dup-conflict"),
            action=lambda: ("nope", ()),
            updated_at=_UTC_LATER,
        )

    # Custom TxCommitResult(outcome="lost") skips sink.
    sink_before = len(sink.calls)
    lost_res = tx_engine.run_locked_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        tx_id=TxId("tx-custom-lost"),
        action=lambda: TxCommitResult(outcome="lost", value=None, winner_rev=Revision(1)),
        updated_at=_UTC_LATER,
    )
    assert lost_res.outcome == "lost"
    assert len(sink.calls) == sink_before

    # Shared scope lock conflicting with scope_touches is rejected.
    with pytest.raises(LockOrderViolationError, match="scope_fence_write_requires_exclusive"):
        tx_engine.run_locked_tx(
            locks=(LockSpec(locks.scope_key(_SCOPE_GROUP), mode="shared", create=False),),
            scope_touches=(_touch(min_source_rev=3),),
            tx_id=TxId("tx-sh-conflict"),
            action=lambda: ("nope", ()),
            updated_at=_UTC_LATER,
        )

    # Non-empty caller lock stack is rejected upfront before entry.
    with locks.shared(locks.schema_key(), create=False):
        with pytest.raises(LockOrderViolationError, match="lock_stack_not_empty"):
            tx_engine.run_locked_tx(
                locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
                tx_id=TxId("tx-dirty-stack"),
                action=lambda: ("nope", ()),
                updated_at=_UTC_LATER,
            )

    # Verify concurrent thread blocking does not interfere with SCHEMA(10, EX) release.
    blocker_done = threading.Event()
    started = time.monotonic()

    def _acquire_sh() -> None:
        with locks.shared(locks.schema_key(), create=False):
            blocker_done.set()

    thread = threading.Thread(target=_acquire_sh)
    thread.start()
    assert blocker_done.wait(timeout=5.0)
    thread.join(timeout=5.0)
    assert time.monotonic() - started < 5.0
    locks.assert_stack_empty()


def test_class_a_revoked_while_waiting_on_task_lock_fails_closed(tmp_path: Path) -> None:
    layout, storage, locks, scope_fences, sink, tx_engine, cell = _setup(tmp_path, require_class_a=True)
    _install_class_a_cert(layout, storage, locks)

    w2_holds_task = threading.Event()
    w1_waiting_on_task = threading.Event()
    w2_error: list[BaseException] = []
    qual_checks_held_ranks: list[tuple[int, ...]] = []
    real_require = tx_engine.config_store.require_multiwriter_qualified

    def _spy_require() -> MountQualificationRecord:
        qual_checks_held_ranks.append(tuple(key.rank for key, _ in locks.held_locks()))
        return real_require()

    tx_engine.config_store.require_multiwriter_qualified = _spy_require  # type: ignore[method-assign]

    def _writer2() -> None:
        try:
            w2_locks = ProjectLockManager(layout)
            with w2_locks.exclusive(w2_locks.task_key(_TASK_ID), create=True):
                w2_holds_task.set()
                assert w1_waiting_on_task.wait(timeout=5.0)

                def _revoke() -> None:
                    w3_locks = ProjectLockManager(layout)
                    w3_config = ProjectConfigStore(layout, storage=storage, locks=w3_locks)
                    revoked = MountQualificationRecord(
                        qualified=False,
                        qualification_mode="two_endpoint",
                        class_a_qualified=False,
                        canonical_shared_root=os.fspath(layout.shared_root),
                        qualified_at="2026-12-21T10:00:01Z",
                        endpoints=("host-a", "host-b"),
                        report_digest=Digest("c" * 64),
                        checks=tuple((name, False) for name in sorted(REQUIRED_CLASS_A_CHECKS)),
                    )
                    w3_config.write_mount_qualification(revoked)

                revoker = threading.Thread(target=_revoke)
                revoker.start()
                revoker.join(timeout=5.0)
                assert not revoker.is_alive()
        except BaseException as exc:
            w2_error.append(exc)

    class _WaitObserver:
        def on_wait_start(self, key: Any, mode: str) -> None:
            if key.canonical_path == locks.task_key(_TASK_ID).canonical_path and mode == "exclusive":
                w1_waiting_on_task.set()

        def on_wait_end(self, key: Any, mode: str, acquired: bool, waited_ns: int) -> None:
            return None

    t2 = threading.Thread(target=_writer2)
    t2.start()
    assert w2_holds_task.wait(timeout=5.0)

    tx1 = TxId("tx-class-a-race")
    with observe_lock_contention(_WaitObserver()):
        with pytest.raises(FailClosedError) as exc_info:
            tx_engine.run_cell_tx(
                locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
                scope_touches=(_touch(min_source_rev=1),),
                cell=cell,
                expected_rev=ExpectedRevision(Revision(0)),
                tx_id=tx1,
                build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
                updated_at=_UTC,
            )

    t2.join(timeout=5.0)
    assert not w2_error, f"writer2 failed: {w2_error}"
    assert exc_info.value.code == "mount_unqualified"
    # First check ran pre-lock; second check ran while SCHEMA(10), TASK(50), PROJECT_CONFIG(69), SCOPE(81) were held.
    assert qual_checks_held_ranks == [(), (10, 50, 69, 81)]
    assert scope_fences.read_scope_fence(_SCOPE_GROUP) is None
    assert not (layout.task_dir(_TASK_ID) / "v0000000001.json").exists()
    assert sink.calls == []
    locks.assert_stack_empty()


def test_class_a_reuses_caller_project_config_ex_lock(tmp_path: Path) -> None:
    layout, storage, locks, _scope_fences, sink, tx_engine, _cell = _setup(tmp_path, require_class_a=True)
    _install_class_a_cert(layout, storage, locks)
    observed: list[tuple[int, str]] = []
    tx1 = TxId("tx-cfg-ex")
    res = tx_engine.run_locked_tx(
        locks=(LockSpec(locks.project_config_key(), mode="exclusive", create=False),),
        tx_id=tx1,
        action=lambda: (
            observed.extend((key.rank, mode) for key, mode in locks.held_locks()) or "ok",
            (_event(tx1, 1),),
        ),
        updated_at=_UTC,
    )
    assert res.outcome == "won"
    assert observed == [(10, "shared"), (69, "exclusive")]
    assert len(sink.calls) == 1
    locks.assert_stack_empty()


@pytest.mark.parametrize(
    ("mode", "expected_reason"),
    [
        ("empty", ProjectReasonCode.TX_INDETERMINATE),
        ("indeterminate", ProjectReasonCode.DURABILITY_UNKNOWN),
        ("raises", ProjectReasonCode.DURABILITY_UNKNOWN),
        ("bad_nonce", ProjectReasonCode.INVARIANT_VIOLATION),
        ("bad_incarnation", ProjectReasonCode.INVARIANT_VIOLATION),
        ("bad_payload_sha256", ProjectReasonCode.INVARIANT_VIOLATION),
    ],
)
def test_post_won_snapshot_verification_preserves_won_and_reports_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_reason: ProjectReasonCode,
) -> None:
    _layout, _storage, locks, _scope_fences, sink, tx_engine, cell = _setup(tmp_path)
    real_read_version = cell.read_version

    def _patched_read_version(rev: int, *, ensure_durable: bool = False) -> Any:
        if mode == "empty":
            return CellReadEmpty()
        if mode == "indeterminate":
            return CellReadIndeterminate("simulated post-won read error")
        if mode == "raises":
            raise OSError(5, "simulated post-won EIO")
        actual = real_read_version(rev, ensure_durable=ensure_durable)
        assert isinstance(actual, CellReadPresent)
        snap = actual.snapshot
        altered = CellSnapshot(
            cell_incarnation=("0" * 32 if mode == "bad_incarnation" else snap.cell_incarnation),
            rev=snap.rev,
            prev_rev=snap.prev_rev,
            prev_digest=snap.prev_digest,
            tx_id=snap.tx_id,
            commit_nonce=("f" * 32 if mode == "bad_nonce" else snap.commit_nonce),
            payload_sha256=("0" * 64 if mode == "bad_payload_sha256" else snap.payload_sha256),
            payload=snap.payload,
            envelope_sha256=snap.envelope_sha256,
        )
        return CellReadPresent(snapshot=altered)

    monkeypatch.setattr(cell, "read_version", _patched_read_version)
    tx1 = TxId(f"tx-post-{mode[:8].replace('_', '-')}")
    res = tx_engine.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(_touch(min_source_rev=1),),
        cell=cell,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx1,
        build_payload=lambda _snap: ({"step": 1}, (_event(tx1, 1),)),
        updated_at=_UTC,
    )
    assert res.outcome == "won"
    assert res.value is None
    assert res.proof is not None and res.proof.rev == 1
    assert res.winner_rev == Revision(1)
    assert res.winner_tx_id == tx1
    assert res.unknown_reason is None
    assert res.snapshot_unavailable_reason == project_reason(expected_reason)
    assert len(sink.calls) == 1
    locks.assert_stack_empty()


def test_run_locked_tx_pre_mark_check_runs_locked_before_scope_fence(tmp_path: Path) -> None:
    _layout, _storage, locks, scope_fences, sink, tx_engine, _cell = _setup(tmp_path)
    touch = _touch(min_source_rev=1, op_kind="pre_mark_abort")
    tx_fail = TxId("tx-pre-mark-fail")
    order: list[str] = []
    action_called = False

    def _check_raises() -> None:
        locks.assert_held(locks.task_key(_TASK_ID), min_mode="exclusive")
        assert scope_fences.read_scope_fence(touch.scope_key) is None
        order.append("pre_mark_check")
        raise ConflictError("aborted_before_mark", "pre-mark check aborted")

    def _action() -> tuple[str, list[DomainEvent]]:
        nonlocal action_called
        action_called = True
        return "ok", []

    with pytest.raises(ConflictError, match="pre-mark check aborted"):
        tx_engine.run_locked_tx(
            locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
            scope_touches=(touch,),
            tx_id=tx_fail,
            pre_mark_check=_check_raises,
            action=_action,
            updated_at=_UTC,
        )

    assert order == ["pre_mark_check"]
    assert action_called is False
    locks.assert_stack_empty()
    assert scope_fences.read_scope_fence(touch.scope_key) is None
    assert sink.calls == []

    # Passing pre_mark_check proceeds to mark ScopeFence before invoking action.
    tx_ok = TxId("tx-pre-mark-ok")
    seen_pending: list[bool] = []

    def _action_ok() -> tuple[str, list[DomainEvent]]:
        fence = scope_fences.read_scope_fence(touch.scope_key)
        seen_pending.append(fence is not None and tx_ok.value in fence.pending)
        return "ok", [_event(tx_ok, 1)]

    res = tx_engine.run_locked_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(touch,),
        tx_id=tx_ok,
        pre_mark_check=lambda: order.append("pre_mark_ok"),
        action=_action_ok,
        updated_at=_UTC,
    )
    assert res.outcome == "won"
    assert order == ["pre_mark_check", "pre_mark_ok"]
    assert seen_pending == [True]
    assert len(sink.calls) == 1
    locks.assert_stack_empty()


def test_dispatch_committed_events_empty_hint_policy_and_non_won_silence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layout, _storage, locks, _scope_fences, sink, tx_engine, _cell = _setup(tmp_path)
    hint_path = layout.shared_root / "projection" / "activity_hint.json"
    tx_empty_skip = TxId("tx-empty-skip")
    tx_engine.dispatch_committed_events((), tx_id=tx_empty_skip, updated_at=_UTC, emit_hint_on_empty=False)
    assert sink.calls == []
    assert not hint_path.exists()

    hint_calls: list[str] = []
    from qqtools.plugins.qexp.project import tx as tx_mod

    orig_hint = tx_mod.write_activity_hint_monotonic

    def _spy_hint(*args: Any, **kwargs: Any) -> Any:
        hint_calls.append(kwargs["tx_id"].value)
        return orig_hint(*args, **kwargs)

    monkeypatch.setattr(tx_mod, "write_activity_hint_monotonic", _spy_hint)

    tx_empty_hint = TxId("tx-empty-hint")
    tx_engine.dispatch_committed_events((), tx_id=tx_empty_hint, updated_at=_UTC, emit_hint_on_empty=True)
    assert sink.calls == []
    assert hint_calls == [tx_empty_hint.value]

    # Non-won outcomes from run_locked_tx emit zero sink or hint notifications.
    tx_lost = TxId("tx-lost-silent")
    res_lost = tx_engine.run_locked_tx(
        locks=(LockSpec(locks.task_key(_TASK_ID), mode="exclusive"),),
        scope_touches=(),
        tx_id=tx_lost,
        action=lambda: TxCommitResult(outcome="lost", value=None, events=(_event(tx_lost, 1),)),
        updated_at=_UTC,
    )
    assert res_lost.outcome == "lost"
    assert sink.calls == []
    assert hint_calls == [tx_empty_hint.value]

    # Lock held check fires before invoking sink or hint.
    with locks.exclusive(locks.task_key(_TASK_ID)):
        with pytest.raises(LockOrderViolationError):
            tx_engine.dispatch_committed_events(
                (_event(TxId("tx-locked-dispatch"), 1),),
                tx_id=TxId("tx-locked-dispatch"),
                updated_at=_UTC,
                emit_hint_on_empty=False,
            )
