"""Unit tests for sparse Format-7 priority persistence in Group and Task cells."""

from __future__ import annotations

from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp import storage as storage_mod
from qqtools.plugins.qexp.project.group_cell import (
    GROUP_KIND,
    GROUP_SCHEMA_FORMAT,
    GroupAggregate,
    GroupCellStore,
    GroupMemberInterval,
    GroupWorkerEntry,
    compute_group_epoch_digest,
)
from qqtools.plugins.qexp.project.task_cell import (
    TASK_PAYLOAD_KIND,
    TaskActor,
    TaskAggregate,
    TaskControlState,
    TaskSchedulingState,
    TaskSpecRef,
)

_TS = "2026-12-29T00:00:00Z"
_INCARNATION = "a" * 32
_ZERO_DIGEST = "0" * 64
_TX_ID = kernel.TxId("tx-priority-0001")
_OP_ID = kernel.OperationId("op-priority-0001")
_GROUP = kernel.GroupName("train")


def _snapshot(payload: dict[str, object], *, rev: int = 1) -> storage_mod.CellSnapshot:
    return storage_mod.CellSnapshot(
        rev=rev,
        cell_incarnation=_INCARNATION,
        prev_rev=rev - 1,
        prev_digest=_ZERO_DIGEST,
        tx_id=_TX_ID.value,
        commit_nonce="b" * 32,
        payload=payload,
        payload_sha256=storage_mod.canonical_json_digest(payload),
        envelope_sha256=_ZERO_DIGEST,
    )


def _legacy_group_payload() -> dict[str, object]:
    workers = {"gpu-a": GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1)}
    dig = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=1,
        worker_set=workers,
    )
    return {
        "schema_format": GROUP_SCHEMA_FORMAT,
        "kind": GROUP_KIND,
        "name": _GROUP.value,
        "dispatch_state": "active",
        "dispatch_epoch": 1,
        "worker_set_epoch": 1,
        "group_epoch_digest": dig.value,
        "next_seq": 1,
        "pending_submission": None,
        "member_intervals": {"hot": [], "intervals_root": None},
        "worker_set": {
            "gpu-a": {
                "state": "active",
                "scheduling_role": "primary",
                "gpu_limit_gpus": 4,
                "state_epoch": 1,
                "removal_obligation_id": None,
            }
        },
        "cancellation_barriers": [],
        "completed_high_watermark": 0,
        "observation_policy": {"live_progress_mode": "off"},
        "updated_at": _TS,
        "actor": None,
    }


def _make_task(*, expedited: bool = False) -> TaskAggregate:
    return TaskAggregate(
        rev=kernel.Revision(1),
        cell_incarnation=kernel.Incarnation(_INCARNATION),
        task_id=kernel.TaskId("000000000001"),
        name="priority-job",
        created_at=_TS,
        updated_at=_TS,
        actor=TaskActor(kernel.PrincipalKind.CLI, kernel.MachineName("gpu-a")),
        group_name=_GROUP,
        group_seq=1,
        submission_op_id=_OP_ID,
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/work",
            spec_digest=kernel.Digest(_ZERO_DIGEST),
        ),
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP),
        scheduling=TaskSchedulingState(queue_rank=10, expedited=expedited),
        depends_on_task_ids=(),
        phase="queued",
        phase_changed_at=_TS,
        control=TaskControlState(),
        fencing_epoch=0,
        next_attempt_number=1,
    )


def test_group_sparse_priority_round_trip_and_digest(tmp_path: Path) -> None:
    legacy = _legacy_group_payload()
    assert "priority" not in legacy
    legacy_bytes = storage_mod.canonical_json_bytes(legacy)

    agg = GroupAggregate.from_cell_snapshot(_snapshot(legacy))
    assert agg.priority is kernel.GroupPriority.NORMAL
    assert "priority" not in agg.to_payload()
    assert storage_mod.canonical_json_bytes(agg.to_payload()) == legacy_bytes

    workers = {"gpu-a": GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1)}
    dig_omitted = compute_group_epoch_digest(
        group_name=_GROUP, dispatch_state="active", dispatch_epoch=1, worker_set_epoch=1, worker_set=workers
    )
    dig_normal = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=1,
        worker_set=workers,
        priority=kernel.GroupPriority.NORMAL,
    )
    dig_high = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=1,
        worker_set=workers,
        priority=kernel.GroupPriority.HIGH,
    )
    dig_low = compute_group_epoch_digest(
        group_name=_GROUP,
        dispatch_state="active",
        dispatch_epoch=1,
        worker_set_epoch=1,
        worker_set=workers,
        priority="low",
    )
    assert dig_omitted == dig_normal
    assert len({dig_normal.value, dig_high.value, dig_low.value}) == 3

    store = GroupCellStore(tmp_path)
    for prio in (kernel.GroupPriority.HIGH, kernel.GroupPriority.LOW):
        payload = store.prepare_group_write(
            group_name=_GROUP,
            tx_id=_TX_ID,
            dispatch_epoch=1,
            worker_set_epoch=1,
            worker_set=workers,
            priority=prio,
            updated_at=_TS,
        )
        assert payload["priority"] == prio.value
        loaded = GroupAggregate.from_cell_snapshot(_snapshot(payload))
        assert loaded.priority is prio
        appended = store.append_member_interval(
            loaded,
            GroupMemberInterval(1, 1, _OP_ID, 1, kernel.Digest(_ZERO_DIGEST)),
            tx_id=_TX_ID,
            updated_at=_TS,
        )
        assert appended["priority"] == prio.value


@pytest.mark.parametrize("bad_priority", ["urgent", "HIGH", 1, True, None])
def test_group_invalid_priority_and_unknown_key_fail_closed(bad_priority: object) -> None:
    payload = _legacy_group_payload()
    payload["priority"] = bad_priority
    with pytest.raises(kernel.FailClosedError):
        GroupAggregate.from_cell_snapshot(_snapshot(payload))

    unknown = _legacy_group_payload()
    unknown["extra_priority_field"] = "high"
    with pytest.raises(kernel.FailClosedError):
        GroupAggregate.from_cell_snapshot(_snapshot(unknown))


def test_task_sparse_expedited_round_trip_and_digest() -> None:
    default_task = _make_task(expedited=False)
    default_payload = default_task.to_payload()
    assert default_payload["kind"] == TASK_PAYLOAD_KIND
    assert "expedited" not in default_payload["scheduling"]
    assert "expedited" not in default_task.scheduling.to_dict()

    default_digest = storage_mod.canonical_json_digest(default_payload)
    reloaded = TaskAggregate.from_cell_snapshot(_snapshot(default_payload))
    assert reloaded.scheduling.expedited is False
    assert "expedited" not in reloaded.to_payload()["scheduling"]
    assert storage_mod.canonical_json_digest(reloaded.to_payload()) == default_digest

    exp_task = _make_task(expedited=True)
    exp_payload = exp_task.to_payload()
    assert exp_payload["scheduling"]["expedited"] is True
    assert exp_task.scheduling.to_dict()["expedited"] is True
    assert storage_mod.canonical_json_digest(exp_payload) != default_digest

    exp_reloaded = TaskAggregate.from_cell_snapshot(_snapshot(exp_payload))
    assert exp_reloaded.scheduling.expedited is True
    assert exp_reloaded.to_payload()["scheduling"]["expedited"] is True


@pytest.mark.parametrize("bad_expedited", [1, 0, "yes", "true", None])
def test_task_invalid_expedited_and_unknown_key_fail_closed(bad_expedited: object) -> None:
    base_payload = _make_task(expedited=False).to_payload()

    bad = {**base_payload, "scheduling": {**base_payload["scheduling"], "expedited": bad_expedited}}
    with pytest.raises(kernel.ValidationError):
        TaskSchedulingState.from_dict(bad["scheduling"])
    with pytest.raises(kernel.FailClosedError):
        TaskAggregate.from_cell_snapshot(_snapshot(bad))

    unknown = {**base_payload, "scheduling": {**base_payload["scheduling"], "extra_key": True}}
    with pytest.raises(kernel.FailClosedError):
        TaskSchedulingState.from_dict(unknown["scheduling"])
    with pytest.raises(kernel.FailClosedError):
        TaskAggregate.from_cell_snapshot(_snapshot(unknown))
