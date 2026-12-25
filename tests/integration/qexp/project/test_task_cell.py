"""Integration tests for ``qexp_v2.project.task_cell``."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    BootId,
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    FencingToken,
    GatherBinding,
    GatherId,
    Generation,
    GroupName,
    HostId,
    Incarnation,
    Lane,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PlacementMode,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore
from qqtools.plugins.qexp.project.events import ProjectReasonCode
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import TASK_MAX_BYTES, ProjectLayout
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.scope_fence import ScopeTouch
from qqtools.plugins.qexp.project.task_cell import (
    TASK_HOT_DECISIONS_MAX_BYTES,
    TASK_HOT_DECISIONS_MAX_ITEMS,
    TASK_HOT_DETACHED_MAX_BYTES,
    TASK_HOT_DETACHED_MAX_ITEMS,
    TASK_HOT_RELEASES_MAX_BYTES,
    TASK_HOT_RELEASES_MAX_ITEMS,
    DetachedAttemptEntry,
    ReleaseDueRecord,
    SharedTaskLockRank,
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskArchiveRef,
    TaskCellStore,
    TaskControlState,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
    TxDecisionRecord,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import (
    CausalVerificationIndeterminateError,
    DurableStore,
    Lost,
    RecordSizeError,
    Unknown,
    canonical_json_digest,
    encoded_json_size,
    read_only_guard,
)

_T0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T10:00:00Z"
_RUNTIME_ID = RuntimeId("a" * 64)
_BOOT_ID = BootId("12345678-1234-5678-1234-567812345678")
_HOST_ID = HostId("host-gpu-01")
_MACHINE = MachineName("gpu-01")
_PROJECT_ID = ProjectId("proj-task-cell")
_INC = Incarnation("b" * 32)
_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_INC,
)


def _ts(offset_seconds: int) -> str:
    return (_T0 + timedelta(seconds=offset_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> Digest:
    return Digest(canonical_json_digest({"label": label}))


def _setup(
    tmp_path: Path,
) -> tuple[ProjectLayout, DurableStore, ProjectLockManager, ProjectBlobStore, ProjectTx, TaskCellStore]:
    root = tmp_path / ".qexp"
    storage = DurableStore()
    identity = initialize_shared_root(root, storage=storage, project_id=_PROJECT_ID, created_at=_T0)
    layout = ProjectLayout(identity.canonical_shared_root)
    locks = ProjectLockManager(layout)
    blobs = ProjectBlobStore(layout, storage=storage, locks=locks)
    tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        require_class_a_for_multiwriter=False,
    )
    store = TaskCellStore(layout, storage=storage, locks=locks, blob_store=blobs)
    return layout, storage, locks, blobs, tx, store


def _base_task(task_id: TaskId, *, inline_spec: dict[str, Any] | None = None) -> TaskAggregate:
    spec_payload = inline_spec if inline_spec is not None else {"command": ["python", "train.py"]}
    return TaskAggregate(
        task_id=task_id,
        name="train-resnet50",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        phase="queued",
        phase_changed_at=_T0_STR,
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=2,
            requested_cpus=None,
            working_directory="/workspace/exp",
            spec_digest=_digest(f"spec-{task_id.value}"),
            inline_spec=spec_payload,
        ),
        placement=TaskPlacement(PlacementMode.GROUP, ()),
        scheduling=TaskSchedulingState(queue_rank=10, ready_generation=1),
        actor=TaskActor.from_verified(_ACTOR),
        submission_op_id=OperationId("sub-001"),
        group_name=GroupName("exp-a"),
        group_seq=1,
        control=TaskControlState(),
    )


def _make_decision(index: int, *, tx_id: str | None = None, summary: dict[str, Any] | None = None) -> TxDecisionRecord:
    return TxDecisionRecord(
        tx_id=TxId(tx_id if tx_id is not None else f"tx-{index:04d}"),
        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION if index % 2 == 0 else TxSubjectKind.COMMIT_CLAIM,
        op_kind="queue_control" if index % 2 == 0 else "commit_claim",
        outcome="committed" if index % 3 != 0 else "sealed_rejected",
        commit_nonce=f"{index:032x}",
        input_digest=_digest(f"in-{index}"),
        rev=index,
        summary=summary if summary is not None else {"idx": index},
    )


def _make_detached(task_id: TaskId, index: int) -> DetachedAttemptEntry:
    return DetachedAttemptEntry(
        attempt_id=AttemptId(task_id, index),
        attempt_number=index,
        fencing_token=FencingToken(index),
        machine_name=_MACHINE,
        acquisition_id=AcquisitionId(f"acq-{index:04d}"),
        launch_id=LaunchId(f"lch-{index:04d}"),
        superseded_tx_id=TxId(f"sup..{index:04d}"),
        superseded_at=_ts(index),
        settled_ref=None,
    )


def _make_release(task_id: TaskId, index: int) -> ReleaseDueRecord:
    return ReleaseDueRecord(
        effect_id=f"rel-{index:04d}",
        acquisition_id=AcquisitionId(f"acq-{index:04d}"),
        machine_name=_MACHINE,
        attempt_id=AttemptId(task_id, index),
        fencing_token=FencingToken(index),
        reason="lease_expired_before_launch",
        source_tx_id=TxId(f"rel..tx-{index:04d}"),
        source_rev=index,
        payload_digest=_digest(f"rel-{index}"),
    )


def _publish(
    tx: ProjectTx,
    store: TaskCellStore,
    task_id: TaskId,
    expected_rev: int,
    tx_id: TxId,
    agg: TaskAggregate,
    pre_commit: Any,
    *,
    commit_nonce: str | None = None,
) -> int:
    res = store.publish_task_via_tx(
        tx,
        task_id,
        expected_rev=ExpectedRevision(Revision(expected_rev)),
        tx_id=tx_id,
        build_update=lambda _cur: (agg, pre_commit, ()),
        scope_touches=(
            ScopeTouch(
                scope_key=ScopeKey("ready:group.exp-a"),
                entity_kind="task",
                subject_id=task_id.value,
                min_source_rev=expected_rev + 1,
                op_kind="task_update",
            ),
        ),
        actor=_ACTOR,
        updated_at=_ts(expected_rev + 1),
        commit_nonce=Nonce(commit_nonce) if commit_nonce is not None else None,
    )
    assert res.outcome == "won"
    assert res.winner_rev is not None
    return res.winner_rev.value


def test_lock_rank_head_limit_full_roundtrip_and_blob_overflows(tmp_path: Path) -> None:
    assert SharedTaskLockRank.TASK == 50
    assert [member.name for member in SharedTaskLockRank] == ["TASK"]

    layout, _storage, _locks, blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(1)
    attempt_id = AttemptId(task_id, 1)
    base = _base_task(task_id)

    claimant = LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_INC,
        acquisition_id=AcquisitionId("acq-1"),
        attempt_id=attempt_id,
        fencing_token=FencingToken(1),
        launch_id=LaunchId("lch-1"),
        runner_nonce=Nonce("c" * 32),
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=1234,
        wrapper_start_ticks=5678,
    )
    proc_id = ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=1234,
        wrapper_start_ticks=5678,
        process_group_id=1235,
        process_group_start_ticks=5679,
    )
    active_claim = TaskActiveClaim(
        attempt_id=attempt_id,
        attempt_number=1,
        fencing_token=FencingToken(1),
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        registration_generation=_INC,
        acquisition_id=AcquisitionId("acq-1"),
        assigned_gpus=(0, 1),
        assigned_cpus=0,
        authority_mode=AuthorityMode.HOLDER_BOUND,
        clock_evidence={"observation_id": "obs-1", "bound_seconds": 0.002},
        initial_lease_expires_at=_ts(120),
        group_dispatch_epoch=1,
        group_worker_set_epoch=2,
        admitted_as_borrow=False,
        termination_decision={"decision_id": "term-1"},
    )
    current_attempt = TaskCurrentAttempt(
        attempt_id=attempt_id,
        attempt_number=1,
        phase="running",
        launch_id=LaunchId("lch-1"),
        launch_authorized_at=_ts(1),
        launch_handoff_timeout_seconds=30.0,
        launch_consumed=True,
        launch_claimant=claimant,
        process_identity=proc_id,
        timestamps={"claimed_at": _ts(0), "running_at": _ts(2)},
    )

    large_spec = {"command": ["python", "train.py"], "payload": "x" * 2_500}
    many_deps = tuple(_task_id(100 + idx) for idx in range(70))
    bounded, pre_commit = store.prepare_overflows(
        base,
        tx_id=TxId("tx-init"),
        inline_spec=large_spec,
        depends_on_task_ids=many_deps,
        phase="running",
        scheduling=TaskSchedulingState(
            queue_rank=10,
            ready_generation=2,
            paused=False,
            gather=GatherBinding(GatherId("gth-1"), _MACHINE, Generation(3)),
        ),
        active_claim=active_claim,
        current_attempt=current_attempt,
        last_archive_ref=TaskArchiveRef("attempts/x/1.a.json", "claims/archive/x/1.a.json", _digest("arch")),
        fencing_epoch=1,
        next_attempt_number=2,
        add_decisions=(_make_decision(1),),
    )

    assert bounded.spec_ref.inline_spec is None
    assert bounded.spec_ref.blob_ref is not None
    assert bounded.depends_on_task_ids == ()
    assert bounded.depends_on_blob_ref is not None

    rev = _publish(tx, store, task_id, 0, TxId("tx-init"), bounded, pre_commit)
    head_file = layout.task_dir(task_id) / f"v{rev:010d}.json"
    assert head_file.stat().st_size <= TASK_MAX_BYTES

    with read_only_guard():
        loaded = store.read_task(task_id, ensure_durable=True)
        assert loaded is not None
        assert loaded.rev == Revision(1)
        assert loaded.active_claim == active_claim
        assert loaded.current_attempt == current_attempt
        assert loaded.current_attempt is not None
        assert loaded.current_attempt.launch_claimant == claimant
        assert loaded.current_attempt.process_identity == proc_id
        assert store.resolve_spec_payload(loaded) == large_spec
        assert store.resolve_depends_on_task_ids(loaded) == tuple(sorted(many_deps))
        assert blobs.read_json(loaded.spec_ref.blob_ref or "") == large_spec

    # Direct TaskSpecRef > 2048 B is rejected strictly.
    with pytest.raises(RecordSizeError):
        TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=_digest("huge"),
            inline_spec={"blob": "z" * 2_100},
        )


def _commit_decisions(
    tx: ProjectTx,
    store: TaskCellStore,
    task_id: TaskId,
    base: TaskAggregate,
    decisions: list[TxDecisionRecord],
    *,
    start_rev: int = 0,
) -> tuple[TaskAggregate, int]:
    """Commit decisions sequentially so every evicted cold record was previously committed."""
    current = base
    rev = start_rev
    for decision in decisions:
        next_agg, pre_commit = store.prepare_overflows(
            current, tx_id=decision.tx_id, add_decisions=(decision,), updated_at=_ts(rev + 1)
        )
        assert decision.tx_id.value in next_agg.tx_decisions.hot
        rev = _publish(
            tx, store, task_id, rev, decision.tx_id, next_agg, pre_commit, commit_nonce=decision.commit_nonce
        )
        reloaded = store.read_task(task_id, ensure_durable=True)
        assert reloaded is not None
        current = reloaded
    return current, rev


def test_tx_decisions_overflow_count_and_bytes_with_dotdot_tx_id(tmp_path: Path) -> None:
    layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(2)
    base = _base_task(task_id)

    decisions = [_make_decision(idx, tx_id=f"tx..dot-{idx:04d}") for idx in range(1, 66)]
    # P0-2: batch larger than hot budget MUST be rejected before pre-archiving uncommitted decisions.
    with pytest.raises(ValidationError) as over_exc:
        store.prepare_overflows(base, tx_id=TxId("tx-bulk"), add_decisions=decisions)
    assert over_exc.value.code == "new_decisions_exceed_hot_budget"

    # P0-2: orphan cold decision file has zero authority before any winning Task head exists.
    orphan_tx = TxId("tx-orphan-cold")
    orphan_dec = _make_decision(999, tx_id=orphan_tx.value)
    decisions_dir = layout.task_decisions_dir(task_id)
    decisions_dir.mkdir(parents=True, exist_ok=True)
    DurableStore().create_if_absent_json(
        layout.task_decision_file(task_id, orphan_tx), orphan_dec.to_cold_dict(), max_bytes=4096
    )
    assert store.lookup_tx_decision(task_id, orphan_tx, ensure_durable=True) is None

    loaded, rev = _commit_decisions(tx, store, task_id, base, decisions)
    assert len(loaded.tx_decisions.hot) <= TASK_HOT_DECISIONS_MAX_ITEMS
    assert encoded_json_size({k: v.to_hot_dict() for k, v in loaded.tx_decisions.hot.items()}) <= (
        TASK_HOT_DECISIONS_MAX_BYTES
    )
    assert loaded.tx_decisions.cold_count == 65 - len(loaded.tx_decisions.hot)
    head_file = layout.task_dir(task_id) / f"v{rev:010d}.json"
    assert head_file.stat().st_size <= TASK_MAX_BYTES

    with read_only_guard():
        for expected in decisions:
            found = store.lookup_tx_decision(task_id, expected.tx_id, snapshot=loaded, ensure_durable=True)
            assert found == expected

    # P0-2: running pre_commit_writes() for an unpublished candidate leaves the new decision invisible.
    unpub_dec = _make_decision(500, tx_id="tx-unpub-500")
    unpub_head, unpub_pre_commit = store.prepare_overflows(loaded, tx_id=unpub_dec.tx_id, add_decisions=(unpub_dec,))
    assert unpub_dec.tx_id.value in unpub_head.tx_decisions.hot
    unpub_pre_commit()
    assert not layout.task_decision_file(task_id, unpub_dec.tx_id).exists()
    assert store.lookup_tx_decision(task_id, unpub_dec.tx_id, ensure_durable=True) is None
    assert store.build_causal_chain_verifier(task_id)(rev, unpub_dec.tx_id.value, unpub_dec.commit_nonce) is False

    # Byte-limit overflow triggers even when item count <= 32.
    fat_decisions = [
        _make_decision(rev + 1 + idx, tx_id=f"fat-{idx:02d}", summary={"note": "s" * 500}) for idx in range(10)
    ]
    loaded2, _rev2 = _commit_decisions(tx, store, task_id, loaded, fat_decisions, start_rev=rev)
    assert len(loaded2.tx_decisions.hot) < 10
    assert encoded_json_size({k: v.to_hot_dict() for k, v in loaded2.tx_decisions.hot.items()}) <= (
        TASK_HOT_DECISIONS_MAX_BYTES
    )
    assert loaded2.tx_decisions.cold_count > loaded.tx_decisions.cold_count
    for expected in fat_decisions:
        assert store.lookup_tx_decision(task_id, expected.tx_id, ensure_durable=True) == expected


def test_detached_live_attempts_105_multipage_and_settle_first(tmp_path: Path) -> None:
    layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(3)
    base = _base_task(task_id)

    entries = [_make_detached(task_id, idx) for idx in range(1, 106)]
    bounded, pre_commit = store.prepare_overflows(base, tx_id=TxId("tx..detached"), add_detached=entries)
    assert len(bounded.detached_live_attempts.hot) <= TASK_HOT_DETACHED_MAX_ITEMS
    assert encoded_json_size([item.to_dict() for item in bounded.detached_live_attempts.hot]) <= (
        TASK_HOT_DETACHED_MAX_BYTES
    )
    root = bounded.detached_live_attempts.detached_attempts_root
    assert root is not None
    assert root.page_index >= 3
    assert root.total_live + len(bounded.detached_live_attempts.hot) == 105

    rev = _publish(tx, store, task_id, 0, TxId("tx..detached"), bounded, pre_commit)
    assert (layout.task_dir(task_id) / f"v{rev:010d}.json").stat().st_size <= TASK_MAX_BYTES
    detached_files = sorted(p.name for p in layout.task_detached_dir(task_id).iterdir())
    assert len(detached_files) >= 4
    assert all(".." not in name for name in detached_files)
    assert list(layout.blobs_dir.iterdir()) == []

    loaded = store.read_task(task_id, ensure_durable=True)
    assert loaded is not None
    top_page = store.read_detached_attempts_page(
        task_id, root.page_ref, expected_digest=root.digest, ensure_durable=True
    )
    assert top_page.page_index == root.page_index
    all_live = store.iter_detached_live_attempts(task_id, snapshot=loaded, ensure_durable=True)
    assert all_live == tuple(entries)

    # Settle attempt #1 from the oldest cold page while keeping attempts #2..#105 intact.
    settled, settle_pre_commit = store.prepare_overflows(
        loaded,
        tx_id=TxId("tx-settle-1"),
        settle_detached_attempt_ids=(AttemptId(task_id, 1),),
    )
    rev2 = _publish(tx, store, task_id, rev, TxId("tx-settle-1"), settled, settle_pre_commit)
    assert (layout.task_dir(task_id) / f"v{rev2:010d}.json").stat().st_size <= TASK_MAX_BYTES
    remaining = store.iter_detached_live_attempts(task_id, ensure_durable=True)
    assert remaining == tuple(entries[1:])
    assert len(remaining) == 104


def test_pending_releases_authority_unreferenced_ignored_and_missing_corrupt_fail_closed(tmp_path: Path) -> None:
    layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(4)
    base = _base_task(task_id)

    releases = [_make_release(task_id, idx) for idx in range(1, 10)]
    bounded, pre_commit = store.prepare_overflows(base, tx_id=TxId("tx..rel"), add_releases=releases)
    assert len(bounded.pending_releases.hot) <= TASK_HOT_RELEASES_MAX_ITEMS
    assert encoded_json_size([item.to_dict() for item in bounded.pending_releases.hot]) <= (TASK_HOT_RELEASES_MAX_BYTES)
    assert bounded.pending_releases.pending_releases_root is not None

    # Execute pre-commit writes for an uncommitted candidate page: zero authority before CAS publish.
    orphan_rel = _make_release(task_id, 999)
    orphan_head, orphan_pre_commit = store.prepare_overflows(
        base, tx_id=TxId("tx-orphan"), add_releases=(*releases, orphan_rel)
    )
    orphan_pre_commit()

    # P0-3: durable lookups reject caller-supplied unpublished snapshot when no winning head exists.
    with pytest.raises(FailClosedError) as unverified_exc:
        store.read_release_due(task_id, "rel-0999", snapshot=orphan_head, ensure_durable=True)
    assert unverified_exc.value.code == "unverified_task_snapshot"
    with pytest.raises(FailClosedError):
        store.iter_pending_releases(task_id, snapshot=orphan_head, ensure_durable=True)

    rev = _publish(tx, store, task_id, 0, TxId("tx..rel"), bounded, pre_commit)
    assert (layout.task_dir(task_id) / f"v{rev:010d}.json").stat().st_size <= TASK_MAX_BYTES

    rel_files = sorted(p.name for p in layout.task_releases_dir(task_id).iterdir())
    assert all(name.startswith("p") and ".." not in name for name in rel_files)
    assert not any(name.startswith("rel-") for name in rel_files)

    loaded = store.read_task(task_id, ensure_durable=True)
    assert loaded is not None
    assert store.iter_pending_releases(task_id, snapshot=loaded, ensure_durable=True) == tuple(releases)
    assert store.read_release_due(task_id, "rel-0001", snapshot=loaded, ensure_durable=True) == releases[0]
    # Unreferenced cold page record has zero authority.
    assert store.read_release_due(task_id, "rel-0999", snapshot=loaded, ensure_durable=True) is None

    # P0-3: durable lookups reject stale/unverified snapshots (both cold-paged and hot-only) against winning head.
    with pytest.raises(ConflictError) as stale_exc:
        store.read_release_due(task_id, "rel-0999", snapshot=orphan_head, ensure_durable=True)
    assert stale_exc.value.code == "stale_task_snapshot"
    with pytest.raises(ConflictError):
        store.iter_pending_releases(task_id, snapshot=orphan_head, ensure_durable=True)

    hot_only_orphan, _hot_pre = store.prepare_overflows(
        loaded, tx_id=TxId("tx-hot-orphan"), add_releases=(_make_release(task_id, 888),)
    )
    with pytest.raises(ConflictError) as hot_stale_exc:
        store.read_release_due(task_id, "rel-0888", snapshot=hot_only_orphan, ensure_durable=True)
    assert hot_stale_exc.value.code == "stale_task_snapshot"
    with pytest.raises(ConflictError):
        store.iter_pending_releases(task_id, snapshot=hot_only_orphan, ensure_durable=True)

    # Corrupting the winning-referenced cold page fails closed with DURABILITY_UNKNOWN.
    rel_root = loaded.pending_releases.pending_releases_root
    assert rel_root is not None
    page_path = layout.task_dir(task_id) / rel_root.page_ref
    saved_bytes = page_path.read_bytes()
    page_path.write_bytes(b"{corrupt")
    with pytest.raises(FailClosedError) as corrupt_exc:
        store.read_release_due(task_id, "rel-0001", snapshot=loaded, ensure_durable=True)
    assert corrupt_exc.value.code == "release_page_unavailable"
    assert corrupt_exc.value.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()

    # Deleting the winning-referenced cold page also fails closed.
    page_path.unlink()
    with pytest.raises(FailClosedError) as missing_exc:
        store.iter_pending_releases(task_id, snapshot=loaded, ensure_durable=True)
    assert missing_exc.value.code == "release_page_unavailable"
    assert missing_exc.value.reason == ProjectReasonCode.DURABILITY_UNKNOWN.to_reason_ref()

    # Restore and verify ack removes the release cleanly.
    page_path.write_bytes(saved_bytes)
    acked, ack_pre_commit = store.prepare_overflows(loaded, tx_id=TxId("tx-ack"), ack_release_effect_ids=("rel-0001",))
    _publish(tx, store, task_id, rev, TxId("tx-ack"), acked, ack_pre_commit)
    assert store.read_release_due(task_id, "rel-0001", ensure_durable=True) is None
    assert len(store.iter_pending_releases(task_id, ensure_durable=True)) == len(releases) - 1


def test_archives_and_immutable_tombstone(tmp_path: Path) -> None:
    layout, _storage, _locks, _blobs, _tx, store = _setup(tmp_path)
    task_id = _task_id(5)
    tx_id = TxId("tx..archive-1")

    attempt_path = store.write_attempt_archive(task_id, 1, tx_id, {"attempt": 1, "status": "failed"})
    final_path = store.write_attempt_archive(task_id, 1, tx_id, {"attempt": 1, "final": True}, final=True)
    claim_path = store.write_claim_archive(task_id, FencingToken(3), tx_id, {"token": 3, "machine": "gpu-01"})

    assert attempt_path.exists() and ".final." not in attempt_path.name and ".." not in attempt_path.name
    assert final_path.exists() and final_path.name.startswith("1.final.") and ".." not in final_path.name
    assert claim_path.exists() and claim_path.name.startswith("3.") and ".." not in claim_path.name

    # Idempotent rewrite succeeds; conflicting content fails loudly.
    assert store.write_attempt_archive(task_id, 1, tx_id, {"attempt": 1, "status": "failed"}) == attempt_path
    with pytest.raises(ConflictError):
        store.write_attempt_archive(task_id, 1, tx_id, {"attempt": 1, "status": "succeeded"})
    with pytest.raises(ConflictError):
        store.write_claim_archive(task_id, FencingToken(3), tx_id, {"token": 3, "machine": "gpu-02"})

    tombstone = TaskTombstone(
        task_id=task_id,
        cleanup_obligation_id=OperationId("obl-cleanup-1"),
        cleaned_at=_ts(50),
        cleaned_by_machine=_MACHINE,
        final_task_rev=Revision(7),
        required_machines=(_MACHINE,),
        last_attempt_number=2,
        fencing_epoch=3,
        group_name=GroupName("exp-a"),
        submission_op_id=OperationId("sub-001"),
        acknowledgements={"gpu-01": {"receipt_id": "rcpt-1"}},
    )
    assert not store.has_tombstone(task_id)
    assert store.write_tombstone(tombstone) == layout.tombstone_file(task_id)
    assert store.write_tombstone(tombstone) == layout.tombstone_file(task_id)

    conflict_tombstone = TaskTombstone(
        task_id=task_id,
        cleanup_obligation_id=OperationId("obl-cleanup-2"),
        cleaned_at=_ts(50),
        cleaned_by_machine=_MACHINE,
        final_task_rev=Revision(7),
        required_machines=(_MACHINE,),
        last_attempt_number=2,
        fencing_epoch=3,
    )
    with pytest.raises(ConflictError):
        store.write_tombstone(conflict_tombstone)

    with read_only_guard():
        assert store.has_tombstone(task_id) is True
        assert store.read_tombstone(task_id, ensure_durable=True) == tombstone


def test_causal_chain_verifier_hot_cold_absent_and_indeterminate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, storage, locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(6)
    base = _base_task(task_id)

    decisions = [_make_decision(idx, tx_id=f"c-tx-{idx:04d}") for idx in range(1, 45)]
    bounded, rev = _commit_decisions(tx, store, task_id, base, decisions)

    verifier = store.build_causal_chain_verifier(task_id)
    cold_decision = decisions[0]
    hot_decision = decisions[-1]
    assert cold_decision.tx_id.value not in bounded.tx_decisions.hot
    assert hot_decision.tx_id.value in bounded.tx_decisions.hot

    # Matches hot and cold by commit_nonce; rejects wrong nonce and absent tx_id.
    assert verifier(rev, hot_decision.tx_id.value, hot_decision.commit_nonce) is True
    assert verifier(rev, hot_decision.tx_id.value, "f" * 32) is False
    assert verifier(rev, cold_decision.tx_id.value, cold_decision.commit_nonce) is True
    assert verifier(rev, cold_decision.tx_id.value, "e" * 32) is False
    assert verifier(rev, "provably-absent-tx", "d" * 32) is False

    # Corrupt cold file MUST raise CausalVerificationIndeterminateError (never return False).
    cold_path = layout.task_decision_file(task_id, cold_decision.tx_id)
    saved = cold_path.read_bytes()
    cold_path.write_bytes(b"{broken-json")
    with pytest.raises(CausalVerificationIndeterminateError):
        verifier(rev, cold_decision.tx_id.value, cold_decision.commit_nonce)

    # Through VersionedCasCell.cas_publish, verifier error becomes Unknown(stage="verify_unknown").
    # Advance to rev + 1 first so rev 1 stale publish exercises causal_chain_verifier.
    next_agg, next_pre = store.prepare_overflows(bounded, tx_id=TxId("tx-cv-2"), updated_at=_ts(rev + 10))
    _publish(tx, store, task_id, rev, TxId("tx-cv-2"), next_agg, next_pre)
    with locks.exclusive(locks.task_key(task_id)):
        outcome = store.cell(task_id).cas_publish(
            0,
            base.to_payload(),
            tx_id=cold_decision.tx_id.value,
            commit_nonce=cold_decision.commit_nonce,
            causal_chain_verifier=verifier,
        )
    assert isinstance(outcome, Unknown)
    assert outcome.stage == "verify_unknown"
    cold_path.write_bytes(saved)

    # OSError while reading cold file MUST raise CausalVerificationIndeterminateError.
    orig_read_at = storage.read_bytes_limited_at

    def _boom_read_at(*args: Any, **kwargs: Any) -> bytes:
        raise OSError(os.errno.EIO if hasattr(os, "errno") else 5, "simulated EIO")

    monkeypatch.setattr(storage, "read_bytes_limited_at", _boom_read_at)
    with pytest.raises(CausalVerificationIndeterminateError):
        verifier(rev, cold_decision.tx_id.value, cold_decision.commit_nonce)
    monkeypatch.setattr(storage, "read_bytes_limited_at", orig_read_at)

    # Missing decisions directory when cold_count > 0 MUST raise CausalVerificationIndeterminateError.
    decisions_dir = layout.task_decisions_dir(task_id)
    backup_dir = tmp_path / "decisions-backup"
    decisions_dir.rename(backup_dir)
    with pytest.raises(CausalVerificationIndeterminateError):
        verifier(rev, cold_decision.tx_id.value, cold_decision.commit_nonce)
    backup_dir.rename(decisions_dir)

    # Provably absent cold decision during VersionedCasCell.cas_publish resolves to Lost.
    with locks.exclusive(locks.task_key(task_id)):
        lost_outcome = store.cell(task_id).cas_publish(
            0,
            base.to_payload(),
            tx_id="stale-absent-tx",
            commit_nonce="9" * 32,
            causal_chain_verifier=verifier,
        )
    assert isinstance(lost_outcome, Lost)


def test_orphan_cold_decision_zero_authority_when_cold_count_zero(tmp_path: Path) -> None:
    layout, storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(7)
    base = _base_task(task_id)
    first = _make_decision(1, tx_id="tx-real-1")
    loaded, rev = _commit_decisions(tx, store, task_id, base, [first])
    assert loaded.tx_decisions.cold_count == 0

    orphan_tx = TxId("tx-orphan-zero")
    orphan = _make_decision(2, tx_id=orphan_tx.value)
    decisions_dir = layout.task_decisions_dir(task_id)
    decisions_dir.mkdir(parents=True, exist_ok=True)
    storage.create_if_absent_json(layout.task_decision_file(task_id, orphan_tx), orphan.to_cold_dict(), max_bytes=4096)

    assert store.lookup_tx_decision(task_id, orphan_tx, ensure_durable=True) is None
    assert store.build_causal_chain_verifier(task_id)(rev, orphan_tx.value, orphan.commit_nonce) is False


def test_decision_replay_cannot_overwrite_hot_or_cold_decision(tmp_path: Path) -> None:
    _layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(8)
    base = _base_task(task_id)

    decisions = [_make_decision(idx, tx_id=f"rep-{idx:04d}") for idx in range(1, 40)]
    loaded, rev = _commit_decisions(tx, store, task_id, base, decisions)
    cold_dec = decisions[0]
    hot_dec = decisions[-1]
    assert cold_dec.tx_id.value not in loaded.tx_decisions.hot
    assert hot_dec.tx_id.value in loaded.tx_decisions.hot

    for established in (hot_dec, cold_dec):
        tampered = TxDecisionRecord(
            tx_id=established.tx_id,
            subject_kind=established.subject_kind,
            op_kind=established.op_kind,
            outcome="sealed_rejected" if established.outcome == "committed" else "committed",
            commit_nonce="f" * 32,
            input_digest=established.input_digest,
            rev=rev + 1,
            summary={"tampered": True},
        )
        with pytest.raises(ConflictError) as prep_exc:
            store.prepare_overflows(loaded, tx_id=established.tx_id, add_decisions=(tampered,))
        assert prep_exc.value.code == "tx_decision_already_exists"

        with pytest.raises(ConflictError) as pub_exc:
            store.publish_task_via_tx(
                tx,
                task_id,
                expected_rev=ExpectedRevision(Revision(rev)),
                tx_id=established.tx_id,
                build_update=lambda cur: (cur, lambda: None, ()),  # type: ignore[arg-type,return-value]
                actor=_ACTOR,
                updated_at=_ts(rev + 1),
            )
        assert pub_exc.value.code == "tx_decision_already_exists"


def test_immutable_task_identity_fields_rejected_on_prepare_and_publish(tmp_path: Path) -> None:
    from dataclasses import replace

    _layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(9)
    other_task_id = _task_id(10)
    base = _base_task(task_id)
    rev = _publish(tx, store, task_id, 0, TxId("tx-imm-init"), base, lambda: None)
    loaded = store.read_task(task_id, ensure_durable=True)
    assert loaded is not None

    bad_updates: list[dict[str, Any]] = [
        {"task_id": other_task_id},
        {"created_at": _ts(99)},
        {"submission_op_id": OperationId("sub-other")},
        {"live_progress": True},
    ]
    for update in bad_updates:
        with pytest.raises(ValidationError) as prep_exc:
            store.prepare_overflows(loaded, tx_id=TxId("tx-imm-bad"), **update)
        assert prep_exc.value.code == "immutable_task_field"

        with pytest.raises(ValidationError) as pub_exc:
            store.publish_task_via_tx(
                tx,
                task_id,
                expected_rev=ExpectedRevision(Revision(rev)),
                tx_id=TxId("tx-imm-bad"),
                build_update=lambda cur, u=update: (replace(cur, **u), lambda: None, ()),  # type: ignore[misc]
                actor=_ACTOR,
                updated_at=_ts(rev + 1),
            )
        assert pub_exc.value.code == "immutable_task_field"


def test_r2_chained_unpublished_candidate_and_orphan_provenance(tmp_path: Path) -> None:
    layout, storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(11)
    base = _base_task(task_id)
    rev0 = _publish(tx, store, task_id, 0, TxId("tx-r2-init"), base, lambda: None)
    winning = store.read_task(task_id, ensure_durable=True)
    assert winning is not None and winning.cell_incarnation is not None

    # (a) Chain unpublished candidate A (2,300 B decision) into candidate B (another 2,300 B decision).
    big_a = _make_decision(1, tx_id="tx-big-a", summary={"pad": "a" * 2_300})
    big_b = _make_decision(2, tx_id="tx-big-b", summary={"pad": "b" * 2_300})
    cand_a, _pre_a = store.prepare_overflows(winning, tx_id=big_a.tx_id, add_decisions=(big_a,))
    assert cand_a.cell_incarnation is None and cand_a.rev is None
    with pytest.raises(ConflictError) as prov_exc:
        store.prepare_overflows(cand_a, tx_id=big_b.tx_id, add_decisions=(big_b,))
    assert prov_exc.value.code == "unverified_eviction_provenance"
    assert not layout.task_decision_file(task_id, big_a.tx_id).exists()
    assert not layout.task_decision_file(task_id, big_b.tx_id).exists()

    # (b) Pre-existing orphan cold files with wrong cell_incarnation or future rev stay ignored after cold_count > 0.
    decisions_dir = layout.task_decisions_dir(task_id)
    decisions_dir.mkdir(parents=True, exist_ok=True)
    wrong_inc_tx = TxId("tx-orphan-wrong-inc")
    wrong_inc_dec = _make_decision(901, tx_id=wrong_inc_tx.value)
    storage.create_if_absent_json(
        layout.task_decision_file(task_id, wrong_inc_tx),
        wrong_inc_dec.to_cold_dict(cell_incarnation=Incarnation("f" * 32)),
        max_bytes=4096,
    )
    future_rev_tx = TxId("tx-orphan-future-rev")
    future_rev_dec = _make_decision(902, tx_id=future_rev_tx.value)
    future_payload = future_rev_dec.to_cold_dict(cell_incarnation=winning.cell_incarnation)
    future_payload["rev"] = 999
    storage.create_if_absent_json(
        layout.task_decision_file(task_id, future_rev_tx),
        future_payload,
        max_bytes=4096,
    )

    decisions = [_make_decision(rev0 + idx, tx_id=f"legit-{idx:04d}") for idx in range(1, 40)]
    loaded, rev = _commit_decisions(tx, store, task_id, winning, decisions, start_rev=rev0)
    assert loaded.tx_decisions.cold_count > 0

    verifier = store.build_causal_chain_verifier(task_id)
    for orphan_dec in (wrong_inc_dec, future_rev_dec):
        assert store.lookup_tx_decision(task_id, orphan_dec.tx_id, ensure_durable=True) is None
        assert verifier(rev, orphan_dec.tx_id.value, orphan_dec.commit_nonce) is False
    assert store.lookup_tx_decision(task_id, decisions[0].tx_id, ensure_durable=True) == decisions[0]
    assert verifier(rev, decisions[0].tx_id.value, decisions[0].commit_nonce) is True


def test_r2_decision_table_transition_validation_and_idempotent_replay(tmp_path: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.project.task_cell import PageChainRoot, TxDecisionTable

    _layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(12)
    base = _base_task(task_id)
    decisions = [_make_decision(idx, tx_id=f"r2d-{idx:04d}") for idx in range(1, 40)]
    loaded, rev = _commit_decisions(tx, store, task_id, base, decisions)
    cold_dec = decisions[0]
    hot_dec = decisions[-1]
    assert loaded.tx_decisions.cold_count > 0
    assert cold_dec.tx_id.value not in loaded.tx_decisions.hot
    assert hot_dec.tx_id.value in loaded.tx_decisions.hot

    # (a) Silent deletion of hot decision without archival is blocked (with and without cold_count bump).
    assert loaded.tx_decisions.cold_index_root is not None
    bumped_root = PageChainRoot(
        loaded.tx_decisions.cold_index_root.page_ref,
        loaded.tx_decisions.cold_index_root.page_index,
        loaded.tx_decisions.cold_index_root.digest,
        loaded.tx_decisions.cold_count + 1,
    )
    dropped_hot = {k: v for k, v in loaded.tx_decisions.hot.items() if k != hot_dec.tx_id.value}
    with pytest.raises(ValidationError) as count_exc:
        store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=TxId("tx-drop-no-bump"),
            build_update=lambda cur: (
                replace(
                    cur,  # type: ignore[arg-type]
                    tx_decisions=TxDecisionTable(
                        dropped_hot,
                        cur.tx_decisions.cold_count,  # type: ignore[union-attr]
                        cur.tx_decisions.cold_index_root,  # type: ignore[union-attr]
                    ),
                ),
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
    assert count_exc.value.code == "tx_decision_cold_count_mismatch"

    with pytest.raises(ConflictError) as unarch_exc:
        store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=TxId("tx-drop-unarchived"),
            build_update=lambda cur: (
                replace(
                    cur,  # type: ignore[arg-type]
                    tx_decisions=TxDecisionTable(dropped_hot, cur.tx_decisions.cold_count + 1, bumped_root),  # type: ignore[union-attr]
                ),
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
    assert unarch_exc.value.code == "tx_decision_cold_index_replaced"

    # (b) Introducing a hot decision shadowing an existing cold decision under a different outer tx_id is rejected.
    kept_without_one = dict(list(loaded.tx_decisions.hot.items())[1:])
    shadow_hot = {**kept_without_one, cold_dec.tx_id.value: replace(cold_dec, rev=rev + 1)}
    with pytest.raises(ConflictError) as shadow_exc:
        store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=TxId("tx-outer-shadow"),
            build_update=lambda cur: (
                replace(
                    cur,  # type: ignore[arg-type]
                    tx_decisions=TxDecisionTable(shadow_hot, cur.tx_decisions.cold_count + 1, bumped_root),  # type: ignore[union-attr]
                ),
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
    assert shadow_exc.value.code == "tx_decision_already_exists"

    # (c) Resetting cold_count to 0 is rejected.
    with pytest.raises(ValidationError) as reg_exc:
        store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=TxId("tx-reset-cold"),
            build_update=lambda cur: (
                replace(cur, tx_decisions=TxDecisionTable(cur.tx_decisions.hot, 0)),  # type: ignore[arg-type,union-attr]
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
    assert reg_exc.value.code == "tx_decision_cold_count_regression"

    # (d) Identical replay (hot, cold, and stale expected_rev) returns established decision with zero cell mutation;
    #     conflicting replay raises ConflictError.
    def _must_not_run(_cur: TaskAggregate | None) -> Any:
        raise AssertionError("build_update must not run on idempotent replay")

    for established in (hot_dec, cold_dec):
        replay_res = store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=established.tx_id,
            build_update=_must_not_run,
            expected_subject_kind=established.subject_kind,
            expected_input_digest=established.input_digest,
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
        assert replay_res.outcome == "replayed"
        assert replay_res.decision == established
        assert replay_res.winner_tx_id == established.tx_id
        assert replay_res.winner_rev == Revision(established.rev)
        assert replay_res.events == ()

        stale_replay = store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(0)),
            tx_id=established.tx_id,
            build_update=_must_not_run,
            expected_subject_kind=established.subject_kind,
            expected_input_digest=established.input_digest,
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
        assert stale_replay.outcome == "replayed"
        assert stale_replay.decision == established
        assert stale_replay.winner_tx_id == established.tx_id
        assert stale_replay.winner_rev == Revision(established.rev)
        assert stale_replay.events == ()

        with pytest.raises(ConflictError) as conflict_exc:
            store.publish_task_via_tx(
                tx,
                task_id,
                expected_rev=ExpectedRevision(Revision(rev)),
                tx_id=established.tx_id,
                build_update=_must_not_run,
                expected_subject_kind=established.subject_kind,
                expected_input_digest=_digest("different-input"),
                actor=_ACTOR,
                updated_at=_ts(rev + 1),
            )
        assert conflict_exc.value.code == "tx_decision_already_exists"

    after = store.read_task(task_id, ensure_durable=True)
    assert after is not None and after.rev == Revision(rev)


def test_r3_near_future_same_incarnation_orphan_blocked_by_cold_index(tmp_path: Path) -> None:
    layout, storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(13)
    base = _base_task(task_id)
    rev0 = _publish(tx, store, task_id, 0, TxId("tx-r3-init"), base, lambda: None)
    winning = store.read_task(task_id, ensure_durable=True)
    assert winning is not None and winning.cell_incarnation is not None

    # Place a same-incarnation orphan at near-future rev = rev0 + 3, then advance 38 real txs past it.
    orphan_tx = TxId("tx-near-future-orphan")
    orphan_dec = TxDecisionRecord(
        tx_id=orphan_tx,
        subject_kind=TxSubjectKind.COMMIT_CLAIM,
        op_kind="commit_claim",
        outcome="committed",
        commit_nonce="a" * 32,
        input_digest=_digest("orphan-near-future"),
        rev=rev0 + 3,
        summary={"forged": True},
    )
    decisions_dir = layout.task_decisions_dir(task_id)
    decisions_dir.mkdir(parents=True, exist_ok=True)
    storage.create_if_absent_json(
        layout.task_decision_file(task_id, orphan_tx),
        orphan_dec.to_cold_dict(cell_incarnation=winning.cell_incarnation),
        max_bytes=4096,
    )

    decisions = [_make_decision(rev0 + idx, tx_id=f"r3-{idx:04d}") for idx in range(1, 39)]
    loaded, rev = _commit_decisions(tx, store, task_id, winning, decisions, start_rev=rev0)
    assert loaded.tx_decisions.cold_count > 0
    assert loaded.tx_decisions.cold_index_root is not None
    assert rev > orphan_dec.rev

    verifier = store.build_causal_chain_verifier(task_id)
    assert store.lookup_tx_decision(task_id, orphan_tx, ensure_durable=True) is None
    assert verifier(rev, orphan_tx.value, orphan_dec.commit_nonce) is False
    # Legitimate indexed cold decision still resolves and verifies cleanly.
    assert store.lookup_tx_decision(task_id, decisions[0].tx_id, ensure_durable=True) == decisions[0]
    assert verifier(rev, decisions[0].tx_id.value, decisions[0].commit_nonce) is True


def test_r3_cold_decision_budget_includes_cell_incarnation_overhead() -> None:
    from qqtools.plugins.qexp.storage import canonical_json_bytes

    # Choose padding so bare cold JSON fits <= 4096 B, while adding 64-char cell_incarnation exceeds 4096 B.
    probe = TxDecisionRecord(
        tx_id=TxId("tx-boundary"),
        subject_kind=TxSubjectKind.COMMIT_CLAIM,
        op_kind="commit_claim",
        outcome="committed",
        commit_nonce="0" * 32,
        input_digest=_digest("boundary"),
        rev=1,
        summary={"note": ""},
    )
    bare_base = len(canonical_json_bytes(probe.to_cold_dict()))
    with_inc_base = len(canonical_json_bytes(probe.to_cold_dict(cell_incarnation=Incarnation("f" * 64))))
    pad_len = 4096 - bare_base - 10
    assert bare_base + pad_len <= 4096 < with_inc_base + pad_len

    with pytest.raises(RecordSizeError):
        TxDecisionRecord(
            tx_id=TxId("tx-boundary"),
            subject_kind=TxSubjectKind.COMMIT_CLAIM,
            op_kind="commit_claim",
            outcome="committed",
            commit_nonce="0" * 32,
            input_digest=_digest("boundary"),
            rev=1,
            summary={"note": "x" * pad_len},
        )


def test_r3_typed_publish_result_preserves_committed_and_sealed_rejected_on_replay(tmp_path: Path) -> None:
    _layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(14)
    base = _base_task(task_id)

    decisions: list[TxDecisionRecord] = []
    for idx in range(1, 42):
        outcome: Any = "sealed_rejected" if idx in (1, 41) else "committed"
        decisions.append(
            TxDecisionRecord(
                tx_id=TxId(f"res-{idx:04d}"),
                subject_kind=TxSubjectKind.TERMINAL_ATTEMPT
                if outcome == "sealed_rejected"
                else TxSubjectKind.COMMIT_CLAIM,
                op_kind="terminal_attempt" if outcome == "sealed_rejected" else "commit_claim",
                outcome=outcome,
                commit_nonce=f"{idx:032x}",
                input_digest=_digest(f"res-in-{idx}"),
                rev=idx,
                summary={"idx": idx, "outcome": outcome},
            )
        )

    current = base
    rev = 0
    for decision in decisions:
        next_agg, pre_commit = store.prepare_overflows(
            current, tx_id=decision.tx_id, add_decisions=(decision,), updated_at=_ts(rev + 1)
        )
        pub = store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=decision.tx_id,
            build_update=lambda _cur, agg=next_agg, pre=pre_commit: (agg, pre, ()),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
            commit_nonce=Nonce(decision.commit_nonce),
        )
        assert pub.outcome == "won"
        assert pub.decision == decision
        assert pub.task is not None and pub.snapshot is not None and pub.proof is not None
        assert pub.winner_rev == Revision(decision.rev)
        current = pub.task
        rev = pub.winner_rev.value

    cold_sealed = decisions[0]
    hot_sealed = decisions[-1]
    cold_committed = decisions[1]
    hot_committed = decisions[-2]
    assert cold_sealed.outcome == "sealed_rejected" and cold_sealed.tx_id.value not in current.tx_decisions.hot
    assert hot_sealed.outcome == "sealed_rejected" and hot_sealed.tx_id.value in current.tx_decisions.hot
    assert cold_committed.outcome == "committed" and cold_committed.tx_id.value not in current.tx_decisions.hot
    assert hot_committed.outcome == "committed" and hot_committed.tx_id.value in current.tx_decisions.hot

    def _boom(_cur: TaskAggregate | None) -> Any:
        raise AssertionError("build_update must not run on idempotent replay")

    for established in (cold_sealed, hot_sealed, cold_committed, hot_committed):
        for exp_rev in (rev, 0):
            replayed = store.publish_task_via_tx(
                tx,
                task_id,
                expected_rev=ExpectedRevision(Revision(exp_rev)),
                tx_id=established.tx_id,
                build_update=_boom,
                expected_subject_kind=established.subject_kind,
                expected_input_digest=established.input_digest,
                actor=_ACTOR,
                updated_at=_ts(rev + 1),
            )
            assert replayed.outcome == "replayed"
            assert replayed.decision == established
            assert replayed.winner_rev == Revision(established.rev)
            assert replayed.winner_tx_id == established.tx_id
            assert replayed.events == ()

    after = store.read_task(task_id, ensure_durable=True)
    assert after is not None and after.rev == Revision(rev)


def test_r4_cold_index_append_only_continuity_blocks_replacement_and_omitted_prev(tmp_path: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.project.task_cell import PageChainRoot, TxDecisionTable
    from qqtools.plugins.qexp.storage import canonical_json_bytes, sha256_bytes

    layout, durable_store, _locks, _blobs, tx, store = _setup(tmp_path)

    # (a) Initial Task creation with non-empty cold history is rejected.
    fresh_id = _task_id(15)
    fake_root = PageChainRoot("decisions/idx.000000.deadbeefdeadbeef.11223344.json", 0, _digest("fake-init"), 1)
    fresh_with_cold = replace(_base_task(fresh_id), tx_decisions=TxDecisionTable({}, 1, fake_root))
    with pytest.raises(ValidationError) as init_exc:
        store.publish_task_via_tx(
            tx,
            fresh_id,
            expected_rev=ExpectedRevision(Revision(0)),
            tx_id=TxId("tx-init-with-cold"),
            build_update=lambda _cur: (fresh_with_cold, lambda: None, ()),
            actor=_ACTOR,
            updated_at=_ts(1),
        )
    assert init_exc.value.code == "initial_cold_history_forbidden"

    # Build a task with established cold history.
    task_id = _task_id(16)
    base = _base_task(task_id)
    decisions = [_make_decision(idx, tx_id=f"r4c-{idx:04d}") for idx in range(1, 40)]
    loaded, rev = _commit_decisions(tx, store, task_id, base, decisions)
    assert loaded.tx_decisions.cold_count > 0
    assert loaded.tx_decisions.cold_index_root is not None
    assert loaded.cell_incarnation is not None
    old_root = loaded.tx_decisions.cold_index_root

    # (b) Replacing cold_index_root without evicting any hot decision is rejected.
    alt_same_count_root = PageChainRoot(
        "decisions/idx.000000.abcdef12abcdef12.99887766.json",
        old_root.page_index,
        _digest("alt-same-count"),
        old_root.total_live,
    )
    with pytest.raises(ConflictError) as same_count_exc:
        store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=TxId("tx-replace-root-no-evict"),
            build_update=lambda cur: (
                replace(
                    cur,  # type: ignore[arg-type]
                    tx_decisions=TxDecisionTable(
                        cur.tx_decisions.hot,  # type: ignore[union-attr]
                        cur.tx_decisions.cold_count,  # type: ignore[union-attr]
                        alt_same_count_root,
                    ),
                ),
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
    assert same_count_exc.value.code == "tx_decision_cold_index_replaced"

    # (c) Evicting a hot decision with a brand-new cold_index_root that omits the previous winning root is rejected.
    evicted_key = min(loaded.tx_decisions.hot, key=lambda k: (loaded.tx_decisions.hot[k].rev, k))
    evicted_rec = loaded.tx_decisions.hot[evicted_key]
    remaining_hot = {k: v for k, v in loaded.tx_decisions.hot.items() if k != evicted_key}
    cold_bytes = canonical_json_bytes(
        evicted_rec.to_cold_dict(cell_incarnation=loaded.cell_incarnation),
        max_bytes=4096,
        record_type="tx_decision_cold",
    )
    decisions_dir = layout.task_decisions_dir(task_id)
    durable_store.create_if_absent_json(
        layout.task_decision_file(task_id, evicted_rec.tx_id),
        evicted_rec.to_cold_dict(cell_incarnation=loaded.cell_incarnation),
        max_bytes=4096,
    )
    forged_items = [{"tx_id": evicted_rec.tx_id.value, "sha256": sha256_bytes(cold_bytes)}]
    forged_name = "idx.000000.0011223344556677.12345678.json"
    forged_ref = f"decisions/{forged_name}"
    forged_envelope = {
        "schema_format": 7,
        "kind": "tx_decisions_index_page",
        "task_id": task_id.value,
        "page_index": 0,
        "prev_page": None,
        "items": forged_items,
    }
    forged_digest = Digest(sha256_bytes(canonical_json_bytes(forged_envelope)))
    durable_store.create_if_absent_json(decisions_dir / forged_name, forged_envelope, max_bytes=16_384)
    forged_root = PageChainRoot(forged_ref, 0, forged_digest, loaded.tx_decisions.cold_count + 1)

    with pytest.raises(ConflictError) as omit_exc:
        store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=TxId("tx-omit-prev-root"),
            build_update=lambda cur: (
                replace(
                    cur,  # type: ignore[arg-type]
                    tx_decisions=TxDecisionTable(
                        remaining_hot,
                        cur.tx_decisions.cold_count + 1,  # type: ignore[union-attr]
                        forged_root,
                    ),
                ),
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
    assert omit_exc.value.code == "tx_decision_cold_index_replaced"

    # (d) Validly digested extension pointing to exact previous root with a page_index gap (+2) is rejected.
    gapped_index = old_root.page_index + 2
    gapped_name = f"idx.{gapped_index:06d}.1122334455667788.87654321.json"
    gapped_ref = f"decisions/{gapped_name}"
    gapped_envelope = {
        "schema_format": 7,
        "kind": "tx_decisions_index_page",
        "task_id": task_id.value,
        "page_index": gapped_index,
        "prev_page": {
            "page_ref": old_root.page_ref,
            "page_index": old_root.page_index,
            "digest": old_root.digest.value,
        },
        "items": forged_items,
    }
    gapped_digest = Digest(sha256_bytes(canonical_json_bytes(gapped_envelope)))
    durable_store.create_if_absent_json(decisions_dir / gapped_name, gapped_envelope, max_bytes=16_384)
    gapped_root = PageChainRoot(gapped_ref, gapped_index, gapped_digest, loaded.tx_decisions.cold_count + 1)

    with pytest.raises(ConflictError) as gap_exc:
        store.publish_task_via_tx(
            tx,
            task_id,
            expected_rev=ExpectedRevision(Revision(rev)),
            tx_id=TxId("tx-gapped-index-ext"),
            build_update=lambda cur: (
                replace(
                    cur,  # type: ignore[arg-type]
                    tx_decisions=TxDecisionTable(
                        remaining_hot,
                        cur.tx_decisions.cold_count + 1,  # type: ignore[union-attr]
                        gapped_root,
                    ),
                ),
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev + 1),
        )
    assert gap_exc.value.code == "tx_decision_cold_index_replaced"
    after = store.read_task(task_id, ensure_durable=True)
    assert after is not None and after.rev == Revision(rev)
    assert store.lookup_tx_decision(task_id, decisions[0].tx_id, ensure_durable=True) == decisions[0]


def test_r4_missing_indexed_cold_file_still_blocks_hot_shadowing(tmp_path: Path) -> None:
    from dataclasses import replace

    from qqtools.plugins.qexp.project.task_cell import TxDecisionTable

    layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(17)
    base = _base_task(task_id)
    decisions = [_make_decision(idx, tx_id=f"r4m-{idx:04d}") for idx in range(1, 40)]
    loaded, rev = _commit_decisions(tx, store, task_id, base, decisions)
    cold_dec = decisions[0]
    assert loaded.tx_decisions.cold_count > 0
    assert cold_dec.tx_id.value not in loaded.tx_decisions.hot

    # Delete the backing cold file on disk while keeping the winning cold_index_root intact.
    cold_path = layout.task_decision_file(task_id, cold_dec.tx_id)
    assert cold_path.exists()
    cold_path.unlink()

    shadow_rec = replace(cold_dec, rev=rev + 1, summary={"shadow": True})

    # (a) prepare_overflows must reject reintroducing the indexed cold tx_id even when backing file is gone.
    with pytest.raises(ConflictError) as prep_exc:
        store.prepare_overflows(loaded, tx_id=TxId("tx-shadow-prep"), add_decisions=(shadow_rec,))
    assert prep_exc.value.code == "tx_decision_already_exists"

    # (b) Direct non-evicting publish_task_via_tx under a different outer tx_id must also reject hot shadowing.
    task_id2 = _task_id(18)
    base2 = _base_task(task_id2)
    big1 = _make_decision(1, tx_id="r4s-0001", summary={"pad": "a" * 2_200})
    big2 = _make_decision(2, tx_id="r4s-0002", summary={"pad": "b" * 2_200})
    loaded2, rev2 = _commit_decisions(tx, store, task_id2, base2, [big1, big2])
    assert loaded2.tx_decisions.cold_count == 1
    assert big1.tx_id.value not in loaded2.tx_decisions.hot
    assert len(loaded2.tx_decisions.hot) == 1
    layout.task_decision_file(task_id2, big1.tx_id).unlink()

    small_shadow = TxDecisionRecord(
        tx_id=big1.tx_id,
        subject_kind=big1.subject_kind,
        op_kind=big1.op_kind,
        outcome="committed",
        commit_nonce="f" * 32,
        input_digest=_digest("shadow-small"),
        rev=rev2 + 1,
        summary={"shadow": True},
    )
    with pytest.raises(ConflictError) as prep_exc2:
        store.prepare_overflows(loaded2, tx_id=TxId("tx-shadow-prep2"), add_decisions=(small_shadow,))
    assert prep_exc2.value.code == "tx_decision_already_exists"

    with pytest.raises(ConflictError) as direct_shadow_exc:
        store.publish_task_via_tx(
            tx,
            task_id2,
            expected_rev=ExpectedRevision(Revision(rev2)),
            tx_id=TxId("tx-outer-direct-shadow"),
            build_update=lambda cur: (
                replace(
                    cur,  # type: ignore[arg-type]
                    tx_decisions=TxDecisionTable(
                        {**cur.tx_decisions.hot, small_shadow.tx_id.value: small_shadow},  # type: ignore[union-attr]
                        cur.tx_decisions.cold_count,  # type: ignore[union-attr]
                        cur.tx_decisions.cold_index_root,  # type: ignore[union-attr]
                    ),
                ),
                lambda: None,
                (),
            ),
            actor=_ACTOR,
            updated_at=_ts(rev2 + 1),
        )
    assert direct_shadow_exc.value.code == "tx_decision_already_exists"
    after2 = store.read_task(task_id2, ensure_durable=True)
    assert after2 is not None and after2.rev == Revision(rev2)


def test_archive_pair_pure_ref_and_atomic_validation_write(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.layout import CLAIM_ARCHIVE_MAX_BYTES
    from qqtools.plugins.qexp.project.task_cell import TaskCellStore
    from qqtools.plugins.qexp.storage import RecordSizeError

    layout, _storage, locks, _blobs, _tx, store = _setup(tmp_path)
    task_id = _task_id(19)
    tx_id = TxId("tx-pair-001")
    attempt_payload = {"attempt": 1, "status": "failed"}
    claim_payload = {"token": 3, "machine": "gpu-01"}

    # build_archive_pair_ref is pure (zero disk I/O).
    with read_only_guard():
        ref = TaskCellStore.build_archive_pair_ref(
            task_id,
            1,
            FencingToken(3),
            tx_id,
            attempt_payload,
            claim_payload,
        )
    assert not layout.attempt_archive_dir(task_id).exists()
    assert not layout.task_claim_archive_dir(task_id).exists()
    assert ref.attempt_ref.startswith(f"attempts/{task_id.value}/1.")
    assert ".final." not in ref.attempt_ref
    assert ref.claim_ref.startswith(f"claims/archive/{task_id.value}/3.")

    # Oversized claim payload fails BEFORE writing attempt archive.
    with pytest.raises(RecordSizeError):
        store.write_archive_pair(
            task_id,
            1,
            FencingToken(3),
            tx_id,
            attempt_payload,
            {"pad": "x" * (CLAIM_ARCHIVE_MAX_BYTES + 1)},
        )
    assert not (layout.shared_root / ref.attempt_ref).exists()

    # Valid write returns identical ref, is idempotent, and rejects conflicts.
    with locks.exclusive(locks.task_key(task_id)):
        written_ref = store.write_archive_pair(
            task_id,
            1,
            FencingToken(3),
            tx_id,
            attempt_payload,
            claim_payload,
        )
        assert written_ref == ref
        assert (layout.shared_root / ref.attempt_ref).is_file()
        assert (layout.shared_root / ref.claim_ref).is_file()
        assert (
            store.write_archive_pair(
                task_id,
                1,
                FencingToken(3),
                tx_id,
                attempt_payload,
                claim_payload,
            )
            == ref
        )
        with pytest.raises(ConflictError):
            store.write_archive_pair(
                task_id,
                1,
                FencingToken(3),
                tx_id,
                attempt_payload,
                {"token": 3, "machine": "gpu-02"},
            )
        final_path = store.write_attempt_archive(task_id, 1, tx_id, {"attempt": 1, "final": True}, final=True)
    assert final_path.name.startswith("1.final.")


def test_task_live_progress_backward_read_and_roundtrip(tmp_path: Path) -> None:
    _layout, _storage, _locks, _blobs, tx, store = _setup(tmp_path)
    task_id = _task_id(42)
    base = _base_task(task_id)
    rev = _publish(tx, store, task_id, 0, TxId("tx-lp-init"), base, lambda: None)
    loaded = store.read_task(task_id, ensure_durable=True)
    assert loaded is not None and loaded.live_progress is False and rev == 1

    # Simulate an older pre-D3 Format-7 Task snapshot lacking the optional 'live_progress' key.
    from dataclasses import replace

    from qqtools.plugins.qexp.storage import CellSnapshot

    legacy_payload = loaded.to_payload()
    legacy_payload.pop("live_progress")
    legacy_snap = CellSnapshot(
        rev=1,
        cell_incarnation="a" * 32,
        tx_id="tx-legacy",
        prev_rev=0,
        prev_digest=None,
        commit_nonce="b" * 32,
        payload_sha256="c" * 64,
        envelope_sha256="d" * 64,
        payload=legacy_payload,
    )
    decoded_legacy = TaskAggregate.from_cell_snapshot(legacy_snap)
    assert decoded_legacy.live_progress is False

    # Explicit live_progress=True round-trips cleanly.
    task_id_on = _task_id(43)
    base_on = replace(_base_task(task_id_on), live_progress=True)
    _publish(tx, store, task_id_on, 0, TxId("tx-lp-on"), base_on, lambda: None)
    loaded_on = store.read_task(task_id_on, ensure_durable=True)
    assert loaded_on is not None and loaded_on.live_progress is True


def test_winning_archive_rejects_linked_ancestor(tmp_path: Path) -> None:
    from dataclasses import replace

    layout, _, locks, _, _, store = _setup(tmp_path)
    task_id = _task_id(19)
    with locks.exclusive(locks.task_key(task_id)):
        ref = store.write_archive_pair(task_id, 1, FencingToken(3), TxId("tx-pair-001"), {"attempt": 1}, {"token": 3})
    task = replace(_base_task(task_id), last_archive_ref=ref)
    claims = layout.shared_root / "claims"
    moved = tmp_path / "moved"
    claims.rename(moved)
    claims.symlink_to(moved, target_is_directory=True)
    with pytest.raises(FailClosedError) as exc:
        store.verify_winning_archive_pair(task)
    assert exc.value.code == "archive_ref_unsafe"
