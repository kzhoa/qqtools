import pytest

from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, normalize_group_record


def test_task_record_has_no_batch_or_retry_truth(tmp_path):
    task = TaskRecord.new_ranked(
        task_id="task-1",
        machine="gpu-1",
        spec=TaskSpec(["echo", "ok"], str(tmp_path), 1),
        queue_rank=1,
    )
    payload = task.to_dict()["task"]
    assert "batch_id" not in payload
    assert "lineage" not in payload
    assert payload["placement"] == {"mode": "machines", "machines": ["gpu-1"]}


def test_private_legacy_terminal_task_cannot_have_shared_scope(tmp_path):
    raw = TaskRecord.new_ranked(
        task_id="task-1",
        machine="gpu-1",
        spec=TaskSpec(["echo"], str(tmp_path), 1),
        queue_rank=1,
    ).to_dict()
    raw["task"].pop("placement")
    raw["task"].pop("scheduling")
    raw["task"]["placement_policy"] = {
        "home_machine": "gpu-1",
        "sharing_mode": "private",
        "fallback_constraint": "group",
        "offer_after_seconds": None,
    }
    raw["task"]["placement_runtime"] = {
        "queue_scope": "shared",
        "offer_eligible_at": None,
        "offer_clock_evidence": None,
    }
    raw["task"]["state"]["projection"] = "succeeded"
    with pytest.raises(ValueError, match="private"):
        TaskRecord.from_dict(raw)


def test_group_worker_requires_canonical_fields():
    group = {"group": {"worker_set": {"gpu-1": {"state": "active"}}}}

    with pytest.raises(ValueError, match="missing required fields"):
        normalize_group_record(group)


def test_canonical_borrow_worker_encoding_is_readable():
    group = {
        "group": {
            "worker_set": {
                "gpu-1": {
                    "state": "active",
                    "scheduling_role": "borrow",
                    "gpu_limit_gpus": 2,
                }
            }
        }
    }

    normalize_group_record(group)

    assert group["group"]["worker_set"]["gpu-1"]["scheduling_role"] == "borrow"


def test_task_spec_rejects_boolean_gpu_count(tmp_path):
    with pytest.raises(ValueError, match="requested_gpus"):
        TaskSpec(["echo"], str(tmp_path), True)


@pytest.mark.parametrize("lane,gpus,cpus", [("gpu", 1, None), ("cpu", 0, 2)])
def test_task_resource_lane_round_trips(tmp_path, lane, gpus, cpus):
    spec = TaskSpec(["echo", "ok"], str(tmp_path), gpus, cpus, lane)
    task = TaskRecord.new_ranked(task_id="task-1", machine="gpu-1", spec=spec, queue_rank=1)
    assert task.to_dict()["task"]["spec"]["lane"] == lane
    assert TaskRecord.from_dict(task.to_dict()).spec == spec


def test_default_task_spec_serializes_gpu_lane(tmp_path):
    spec = TaskSpec(["echo", "ok"], str(tmp_path), 1)
    assert spec.lane == "gpu"
    assert spec.to_dict()["lane"] == "gpu"


@pytest.mark.parametrize(
    ("change", "error"),
    [({"borrow_limit_gpus": 2}, "obsolete borrow_limit_gpus"), ({"state": "borrow"}, "Worker state is invalid")],
)
def test_group_worker_rejects_invalid_encoding(change, error):
    worker = {"state": "active", "scheduling_role": "borrow", "gpu_limit_gpus": 2, **change}
    with pytest.raises(ValueError, match=error):
        normalize_group_record({"group": {"worker_set": {"gpu-1": worker}}})
