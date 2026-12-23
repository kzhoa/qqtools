"""Integration tests for ``qexp_v2.project.group_cell``."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    CancellationBarrier,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    GroupName,
    Incarnation,
    MachineName,
    OperationId,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    ScopeKey,
    TxId,
    ValidationError,
    VerifiedActor,
    effective_capabilities,
)
from qqtools.plugins.qexp.project.events import DomainEvent, GroupUpdatedEvent
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.group_cell import (
    GROUP_HOT_INTERVALS_MAX_BYTES,
    GROUP_HOT_INTERVALS_MAX_ITEMS,
    GROUP_INTERVAL_PAGE_MAX_BYTES,
    GROUP_MAX_BYTES,
    GroupAggregate,
    GroupCellStore,
    GroupMemberInterval,
    GroupObservationPolicy,
    GroupWorkerEntry,
    PendingSubmissionRef,
    SharedGroupLockRank,
    compact_cancellation_barriers,
    compute_group_epoch_digest,
)
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import SHARED_LOCK_RANKS, LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import (
    DurableStore,
    StagingArea,
    canonical_json_bytes,
    encoded_json_size,
    read_only_guard,
)

_UTC = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = ProjectId("proj-group-test")
_GROUP = GroupName("exp-alpha")
_MACHINE_A = MachineName("gpu-01")
_MACHINE_B = MachineName("gpu-02")


def _actor() -> VerifiedActor:
    return VerifiedActor(
        principal=PrincipalKind.LIVE_AGENT,
        capabilities=effective_capabilities(PrincipalKind.LIVE_AGENT),
        machine_name=_MACHINE_A,
        runtime_id=RuntimeId("a" * 64),
        executor_epoch=Epoch(1),
        registration_generation=Incarnation("reg-gen-1"),
    )


def _digest(char: str) -> Digest:
    return Digest(char * 64)


def _worker(
    *,
    state: str = "active",
    scheduling_role: str = "primary",
    gpu_limit_gpus: int | None = None,
    state_epoch: int = 1,
    removal_obligation_id: OperationId | None = None,
) -> GroupWorkerEntry:
    return GroupWorkerEntry(
        state=state,  # type: ignore[arg-type]
        scheduling_role=scheduling_role,  # type: ignore[arg-type]
        gpu_limit_gpus=gpu_limit_gpus,
        state_epoch=state_epoch,
        removal_obligation_id=removal_obligation_id,
    )


def _interval(index: int, *, page_count: int = 1) -> GroupMemberInterval:
    seq_start = index * 10 + 1
    seq_end = seq_start + 9
    fill = f"{index:064x}"
    return GroupMemberInterval(
        seq_start=seq_start,
        seq_end=seq_end,
        op_id=OperationId(f"sub_{index:04d}"),
        page_count=page_count,
        plan_root_digest=Digest(fill),
    )


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[tuple[DomainEvent, ...]] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.events.append(events)


def _setup_env(
    tmp_path: Path,
) -> tuple[ProjectLayout, DurableStore, ProjectLockManager, GroupCellStore, ScopeFenceStore, ProjectTx, _RecordingSink]:
    shared_root = tmp_path / ".qexp"
    storage = DurableStore()
    locks = ProjectLockManager(shared_root)
    initialize_shared_root(shared_root, storage=storage, project_id=_PROJECT_ID, created_at=_UTC, locks=locks.hierarchy)
    layout = ProjectLayout(shared_root)
    staging = StagingArea(layout.tmp_dir, "project", "group-test")
    group_store = GroupCellStore(layout, storage=storage, locks=locks, staging=staging)
    scope_store = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=storage, locks=locks, staging=staging)
    sink = _RecordingSink()
    tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        scope_fences=scope_store,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    return layout, storage, locks, group_store, scope_store, tx, sink


def test_lock_rank_and_epoch_digest_sensitivity() -> None:
    assert SharedGroupLockRank.GROUP == 40
    assert list(SharedGroupLockRank) == [SharedGroupLockRank.GROUP]
    assert SHARED_LOCK_RANKS["GROUP"] == SharedGroupLockRank.GROUP.value

    workers = {_MACHINE_B.value: _worker(state_epoch=2), _MACHINE_A.value: _worker(gpu_limit_gpus=4)}
    barriers_a = (
        CancellationBarrier(OperationId("obl_2"), high_watermark=20, terminate_running=True, state="active"),
        CancellationBarrier(OperationId("obl_1"), high_watermark=10, terminate_running=False, state="active"),
    )
    barriers_b = (
        CancellationBarrier(OperationId("obl_1"), high_watermark=10, terminate_running=False, state="active"),
        CancellationBarrier(OperationId("obl_done"), high_watermark=99, terminate_running=True, state="completed"),
        CancellationBarrier(OperationId("obl_2"), high_watermark=20, terminate_running=True, state="active"),
    )

    base = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=3,
        worker_set=workers,
        cancellation_barriers=barriers_a,
    )
    same = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=3,
        worker_set=dict(reversed(list(workers.items()))),
        cancellation_barriers=barriers_b,
    )
    assert base == same

    changed_dispatch_state = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="paused",
        dispatch_epoch=1,
        worker_set_epoch=3,
        worker_set=workers,
        cancellation_barriers=barriers_a,
    )
    changed_dispatch_epoch = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=2,
        worker_set_epoch=3,
        worker_set=workers,
        cancellation_barriers=barriers_a,
    )
    changed_worker_epoch = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=4,
        worker_set=workers,
        cancellation_barriers=barriers_a,
    )
    changed_worker_entry = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=3,
        worker_set={**_worker_map_copy(workers), _MACHINE_A.value: _worker(state="draining", gpu_limit_gpus=4)},
        cancellation_barriers=barriers_a,
    )
    changed_barrier = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=3,
        worker_set=workers,
        cancellation_barriers=(
            CancellationBarrier(OperationId("obl_1"), high_watermark=11, terminate_running=False, state="active"),
            CancellationBarrier(OperationId("obl_2"), high_watermark=20, terminate_running=True, state="active"),
        ),
    )
    # removal_obligation_id is intentionally excluded from group_epoch_digest per §4.3(4).
    same_with_removal_id = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=3,
        worker_set={
            **_worker_map_copy(workers),
            _MACHINE_A.value: _worker(gpu_limit_gpus=4, removal_obligation_id=OperationId("obl_rem")),
        },
        cancellation_barriers=barriers_a,
    )
    assert base == same_with_removal_id
    for mutated in (
        changed_dispatch_state,
        changed_dispatch_epoch,
        changed_worker_epoch,
        changed_worker_entry,
        changed_barrier,
    ):
        assert mutated != base

    with pytest.raises(ValidationError) as exc_info:
        GroupAggregate(
            rev=Revision(1),
            cell_incarnation=Incarnation("1" * 32),
            name=_GROUP,
            dispatch_state="active",
            dispatch_epoch=1,
            worker_set_epoch=3,
            group_epoch_digest=_digest("f"),
            next_seq=1,
            pending_submission=None,
            member_intervals_hot=(),
            intervals_root=None,
            worker_set=workers,
            cancellation_barriers=barriers_a,
            completed_high_watermark=0,
            observation_policy=GroupObservationPolicy(),
            updated_at="2026-12-21T10:00:00Z",
            actor=None,
        )
    assert exc_info.value.code == "group_epoch_digest_mismatch"


def _worker_map_copy(workers: dict[str, GroupWorkerEntry]) -> dict[str, GroupWorkerEntry]:
    return dict(workers)


def test_interval_spill_delta_append_and_dotdot_tx_id(tmp_path: Path) -> None:
    layout, _storage, locks, group_store, _scope_store, tx, _sink = _setup_env(tmp_path)
    intervals = [_interval(i) for i in range(45)]
    tricky_tx_id = TxId("tx..spill..1")

    res1 = tx.run_cell_tx(
        locks=[LockSpec(locks.group_key(_GROUP), mode="exclusive")],
        scope_touches=(),
        cell=group_store.cell(_GROUP),
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tricky_tx_id,
        actor=_actor(),
        updated_at=_UTC,
        build_payload=lambda _snap: (
            group_store.prepare_group_write(
                group_name=_GROUP,
                tx_id=tricky_tx_id,
                next_seq=451,
                member_intervals_hot=intervals,
                worker_set={_MACHINE_A.value: _worker()},
                updated_at=_UTC,
                actor=_actor(),
            ),
            (),
        ),
    )
    assert res1.outcome == "won"

    group = group_store.read_group(_GROUP, ensure_durable=True)
    assert group is not None
    assert len(group.member_intervals_hot) <= GROUP_HOT_INTERVALS_MAX_ITEMS
    assert encoded_json_size([i.to_dict() for i in group.member_intervals_hot]) <= GROUP_HOT_INTERVALS_MAX_BYTES
    assert group.intervals_root is not None
    assert group.intervals_root.page_count == 1
    assert group.intervals_root.total_intervals == 45 - len(group.member_intervals_hot)
    assert ".." not in group.intervals_root.page_ref

    head_file = layout.group_dir(_GROUP) / "v0000000001.json"
    assert head_file.stat().st_size <= GROUP_MAX_BYTES
    assert len(canonical_json_bytes(group.to_payload())) <= GROUP_MAX_BYTES

    # Verify page file lives under object-local groups/<name>/intervals/ (not global blobs/).
    interval_files = list(layout.group_intervals_dir(_GROUP).iterdir())
    assert len(interval_files) == 1
    assert interval_files[0].stat().st_size <= GROUP_INTERVAL_PAGE_MAX_BYTES
    assert list(layout.blobs_dir.iterdir()) == []

    page = group_store.read_interval_page(
        _GROUP,
        group.intervals_root.page_ref,
        expected_digest=group.intervals_root.digest,
        ensure_durable=True,
    )
    assert page.group_name == _GROUP
    assert page.prev_page is None
    assert len(page.items) == group.intervals_root.total_intervals

    read_back = group_store.iter_member_intervals(group, ensure_durable=True)
    assert read_back == tuple(intervals)

    # Delta-append one more interval to trigger a second chained cold page.
    extra = _interval(45)
    append_tx_id = TxId("tx..append..2")
    res2 = tx.run_cell_tx(
        locks=[LockSpec(locks.group_key(_GROUP), mode="exclusive")],
        scope_touches=(),
        cell=group_store.cell(_GROUP),
        expected_rev=ExpectedRevision(Revision(1)),
        tx_id=append_tx_id,
        actor=_actor(),
        updated_at=_UTC,
        build_payload=lambda _snap: (
            group_store.append_member_interval(
                group,
                extra,
                tx_id=append_tx_id,
                updated_at=_UTC,
                actor=_actor(),
            ),
            (),
        ),
    )
    assert res2.outcome == "won"

    group2 = group_store.read_group(_GROUP, ensure_durable=True)
    assert group2 is not None
    assert group2.next_seq == extra.seq_end + 1
    assert group2.intervals_root is not None
    assert group2.intervals_root.page_count == 2
    assert group2.intervals_root.total_intervals == group.intervals_root.total_intervals + 1
    page2 = group_store.read_interval_page(
        _GROUP,
        group2.intervals_root.page_ref,
        expected_digest=group2.intervals_root.digest,
        ensure_durable=True,
    )
    assert page2.prev_page is not None
    assert page2.prev_page["page_ref"] == group.intervals_root.page_ref
    assert group_store.iter_member_intervals(_GROUP, ensure_durable=True) == (*intervals, extra)

    # Strict path traversal and symlink rejection.
    for bad_ref in ("../v0000000001.json", "intervals/../v0000000001.json", "/etc/passwd", "pages/p000000.json"):
        with pytest.raises(ValidationError) as exc_info:
            group_store.read_interval_page(_GROUP, bad_ref)
        assert exc_info.value.code == "invalid_interval_page_ref"

    symlink_path = layout.group_intervals_dir(_GROUP) / "p999999.sym.json"
    os.symlink(head_file, symlink_path)
    with pytest.raises(FailClosedError, match="symlink"):
        group_store.read_interval_page(_GROUP, "intervals/p999999.sym.json")


def test_pending_submission_barriers_and_compaction(tmp_path: Path) -> None:
    _layout, _storage, locks, group_store, _scope_store, tx, _sink = _setup_env(tmp_path)
    pending = PendingSubmissionRef(
        op_id=OperationId("sub_pending_1"),
        seq_start=1,
        seq_end=25,
        plan_root_digest=_digest("b"),
        worker_delta={_MACHINE_A.value: {"role": "primary", "gpu_limit_gpus": 2}},
        created_group=True,
    )
    barriers = (
        CancellationBarrier(OperationId("obl_done_1"), high_watermark=12, terminate_running=False, state="completed"),
        CancellationBarrier(OperationId("obl_done_2"), high_watermark=30, terminate_running=True, state="completed"),
        CancellationBarrier(OperationId("obl_active"), high_watermark=40, terminate_running=True, state="active"),
    )

    compacted_active, watermark = compact_cancellation_barriers(barriers, completed_high_watermark=5)
    assert [b.obligation_id.value for b in compacted_active] == ["obl_active"]
    assert watermark == 30

    tx_id = TxId("tx-barriers-1")
    res = tx.run_cell_tx(
        locks=[LockSpec(locks.group_key(_GROUP), mode="exclusive")],
        scope_touches=(),
        cell=group_store.cell(_GROUP),
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx_id,
        actor=_actor(),
        updated_at=_UTC,
        build_payload=lambda _snap: (
            group_store.prepare_group_write(
                group_name=_GROUP,
                tx_id=tx_id,
                dispatch_state="paused",
                dispatch_epoch=2,
                worker_set_epoch=4,
                next_seq=26,
                pending_submission=pending,
                worker_set={
                    _MACHINE_A.value: _worker(
                        state="draining",
                        scheduling_role="borrow",
                        gpu_limit_gpus=2,
                        state_epoch=3,
                        removal_obligation_id=OperationId("obl_rm_1"),
                    )
                },
                cancellation_barriers=barriers,
                completed_high_watermark=5,
                observation_policy=GroupObservationPolicy(live_progress_mode="disabled"),
                updated_at=_UTC,
                actor=_actor(),
            ),
            (),
        ),
    )
    assert res.outcome == "won"

    group = group_store.read_group(_GROUP, ensure_durable=True)
    assert group is not None
    assert group.dispatch_state == "paused"
    assert group.dispatch_epoch == 2
    assert group.worker_set_epoch == 4
    assert group.pending_submission == pending
    assert group.observation_policy == GroupObservationPolicy(live_progress_mode="disabled")
    assert group.completed_high_watermark == 30
    assert len(group.cancellation_barriers) == 1
    assert group.cancellation_barriers[0].obligation_id == OperationId("obl_active")
    assert group.worker_set[_MACHINE_A.value].removal_obligation_id == OperationId("obl_rm_1")
    assert group.group_epoch_digest == compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="paused",
        dispatch_epoch=2,
        worker_set_epoch=4,
        worker_set=group.worker_set,
        cancellation_barriers=group.cancellation_barriers,
    )


def test_project_tx_event_scope_fence_and_readonly_guard(tmp_path: Path) -> None:
    layout, _storage, locks, group_store, scope_store, tx, sink = _setup_env(tmp_path)
    tx_id = TxId("tx-group-publish")
    workers = {_MACHINE_A.value: _worker()}
    expected_digest = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=1,
        worker_set=workers,
    )
    provisional = GroupAggregate(
        rev=Revision(1),
        cell_incarnation=Incarnation("a" * 32),
        name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=1,
        group_epoch_digest=expected_digest,
        next_seq=11,
        pending_submission=None,
        member_intervals_hot=(_interval(0),),
        intervals_root=None,
        worker_set=workers,
        cancellation_barriers=(),
        completed_high_watermark=0,
        observation_policy=GroupObservationPolicy(),
        updated_at="2026-12-21T10:00:00Z",
        actor=None,
    )
    touch = group_store.build_group_scope_touch(provisional, op_kind="group_update", min_source_rev=1)
    assert touch.scope_key == ScopeKey(f"ready:group.{_GROUP.value}")
    assert touch.entity_kind == "group"
    assert touch.domain_meta_updates == {"group_epoch_digest": expected_digest.value}

    event = GroupUpdatedEvent(
        group_name=_GROUP,
        group_rev=Revision(1),
        group_epoch_digest=expected_digest,
        tx_id=tx_id,
    )
    res = tx.run_cell_tx(
        locks=[LockSpec(locks.group_key(_GROUP), mode="exclusive")],
        scope_touches=(touch,),
        cell=group_store.cell(_GROUP),
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=tx_id,
        actor=_actor(),
        updated_at=_UTC,
        build_payload=lambda _snap: (
            group_store.prepare_group_write(
                group_name=_GROUP,
                tx_id=tx_id,
                dispatch_state="active",
                dispatch_epoch=1,
                worker_set_epoch=1,
                next_seq=11,
                member_intervals_hot=(_interval(0),),
                worker_set=workers,
                updated_at=_UTC,
                actor=_actor(),
            ),
            (event,),
        ),
    )
    assert res.outcome == "won"
    assert sink.events == [(event,)]

    fence = scope_store.read_scope_fence(ScopeKey(f"ready:group.{_GROUP.value}"), ensure_durable=True)
    assert fence is not None
    assert fence.domain_meta["group_epoch_digest"] == expected_digest.value

    # Spill a cold page so read_interval_page is also exercised under read_only_guard().
    ro_tx_id = TxId("tx-group-ro-prep")
    ro_group_name = GroupName("exp-ro")
    many_intervals = [_interval(i) for i in range(40)]
    res_ro = tx.run_cell_tx(
        locks=[LockSpec(locks.group_key(ro_group_name), mode="exclusive")],
        scope_touches=(),
        cell=group_store.cell(ro_group_name),
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=ro_tx_id,
        actor=_actor(),
        updated_at=_UTC,
        build_payload=lambda _snap: (
            group_store.prepare_group_write(
                group_name=ro_group_name,
                tx_id=ro_tx_id,
                next_seq=401,
                member_intervals_hot=many_intervals,
                worker_set=workers,
                updated_at=_UTC,
                actor=_actor(),
            ),
            (),
        ),
    )
    assert res_ro.outcome == "won"

    # Remove the dynamic group lock file to prove read-only APIs never recreate or touch GROUP(40).
    ro_lock_path = layout.group_lock_file(ro_group_name)
    ro_lock_path.unlink()
    assert not ro_lock_path.exists()

    before_snapshot = _tree_snapshot(layout.shared_root)
    with read_only_guard("test_group_cell_ro"):
        ro_group = group_store.read_group(ro_group_name, ensure_durable=False)
        assert ro_group is not None
        assert ro_group.intervals_root is not None
        ro_page = group_store.read_interval_page(
            ro_group_name,
            ro_group.intervals_root.page_ref,
            expected_digest=ro_group.intervals_root.digest,
            ensure_durable=False,
        )
        assert ro_page.group_name == ro_group_name
        ro_all = group_store.iter_member_intervals(ro_group_name, ensure_durable=False)
        assert ro_all == tuple(many_intervals)
        assert group_store.read_group(GroupName("exp-missing"), ensure_durable=False) is None

    assert not ro_lock_path.exists()
    assert not layout.group_lock_file(GroupName("exp-missing")).exists()
    assert _tree_snapshot(layout.shared_root) == before_snapshot


def test_group_validation_bounds_and_byte_limit(tmp_path: Path) -> None:
    _layout, _storage, _locks, group_store, _scope_store, _tx, _sink = _setup_env(tmp_path)

    with pytest.raises(ValidationError):
        GroupMemberInterval(
            seq_start=0, seq_end=1, op_id=OperationId("sub_1"), page_count=1, plan_root_digest=_digest("a")
        )
    with pytest.raises(ValidationError):
        GroupMemberInterval(
            seq_start=5, seq_end=4, op_id=OperationId("sub_1"), page_count=1, plan_root_digest=_digest("a")
        )
    with pytest.raises(ValidationError):
        GroupMemberInterval(
            seq_start=1, seq_end=2, op_id=OperationId("sub_1"), page_count=0, plan_root_digest=_digest("a")
        )

    huge_workers = {f"node-{i:04d}": _worker(removal_obligation_id=OperationId("obl_" + "x" * 64)) for i in range(120)}
    with pytest.raises(ValidationError) as exc_info:
        group_store.prepare_group_write(
            group_name=_GROUP,
            tx_id=TxId("tx-oversize"),
            worker_set=huge_workers,
            updated_at=_UTC,
        )
    assert exc_info.value.code == "group_cell_too_large"


def test_group_observation_policy_default_configured_and_legacy_auto() -> None:
    default_pol = GroupObservationPolicy()
    assert default_pol.live_progress_mode == "off"
    assert default_pol.source == "default"
    assert default_pol.effective_live_progress is False
    assert default_pol.to_dict() == {"live_progress_mode": "off"}
    assert GroupObservationPolicy.from_dict(default_pol.to_dict()) == default_pol

    enabled_pol = GroupObservationPolicy(live_progress_mode="on", source="configured")
    assert enabled_pol.effective_live_progress is True
    assert enabled_pol.to_dict() == {"live_progress_mode": "on", "source": "configured"}
    assert GroupObservationPolicy.from_dict(enabled_pol.to_dict()) == enabled_pol

    disabled_cfg_pol = GroupObservationPolicy(live_progress_mode="off", source="configured")
    assert disabled_cfg_pol.effective_live_progress is False
    assert disabled_cfg_pol.to_dict() == {"live_progress_mode": "off", "source": "configured"}
    assert GroupObservationPolicy.from_dict(disabled_cfg_pol.to_dict()) == disabled_cfg_pol

    # Older Format-7 persisted "auto" / "disabled" deterministically evaluate to False.
    legacy_auto = GroupObservationPolicy.from_dict({"live_progress_mode": "auto"})
    assert legacy_auto.live_progress_mode == "auto"
    assert legacy_auto.source == "default"
    assert legacy_auto.effective_live_progress is False

    legacy_disabled = GroupObservationPolicy.from_dict({"live_progress_mode": "disabled"})
    assert legacy_disabled.live_progress_mode == "disabled"
    assert legacy_disabled.effective_live_progress is False


def _tree_snapshot(root: Path) -> dict[str, tuple[int, int, int]]:
    snap: dict[str, tuple[int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            st = os.lstat(full)
            snap[os.path.relpath(full, root)] = (st.st_ino, st.st_size, st.st_mtime_ns)
    return snap
