"""Integration tests for on-disk ranked continuation convergence under byte and slice budgets."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.group_namespace import read_group
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.ready_v3 import (
    BucketAddress,
    BucketEntry,
    BucketMutation,
    RankedContinuation,
    apply_batch_ready_v3_mutations,
    bounded_first_fit_scan,
)
from qqtools.plugins.qexp.runtime.ready_v3.traversal import _continuation_encoded_size
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    return init_shared_root(project_root / ".qexp", machine, runtime_root=(tmp_path / "rt").resolve())


def test_ondisk_ranked_project_converges_across_persisted_slices_exceeding_16kib(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    order = [85] + [i for i in range(90) if i != 85]
    by_idx: dict[int, str] = {}
    for idx in order:
        submitted = submit_specs(
            cfg,
            [{"command": ["echo", str(idx)], "requested_gpus": 1}],
            group_name=f"grp-{idx:03d}",
        )
        by_idx[idx] = submitted[0].task_id

    cont_path = tmp_path / "persisted_cont.json"
    cont: RankedContinuation | None = None
    selected_tid: str | None = None
    slices = 0

    for _ in range(50):
        slices += 1
        reloaded_cfg = RootConfig(
            project_root=cfg.project_root,
            shared_root=cfg.shared_root,
            machine_name="g1",
            runtime_root=cfg.runtime_root,
        )
        budget = SliceBudget(
            policy=WorkBudgetPolicy(
                record_hard_limit=16,
                operation_hard_limit=24,
                soft_deadline_ms=5_000,
                initial_batch_size=4,
            )
        )
        res = bounded_first_fit_scan(
            reloaded_cfg,
            machine_name="g1",
            lane="gpu",
            max_width=1,
            evaluator=lambda _b, _e: "select",
            continuation=cont,
            budget=budget,
            max_continuation_bytes=4096,
        )
        if res["status"] == "selected":
            selected_tid = res["selected"][1].task_id
            break
        assert res["status"] == "budget_reached"
        raw_cont = res["continuation"]
        assert isinstance(raw_cont, RankedContinuation)
        assert _continuation_encoded_size(raw_cont) <= 4096
        cont_path.write_text(json.dumps(raw_cont.to_dict()), encoding="utf-8")
        cont = RankedContinuation.from_dict(_freeze(json.loads(cont_path.read_text(encoding="utf-8"))))

    assert selected_tid == by_idx[85]
    assert slices >= 3


def test_ondisk_mid_scan_group_mutation_invalidates_stale_continuation_and_reconverges(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    for idx in range(60):
        submit_specs(
            cfg,
            [{"command": ["echo", str(idx)], "requested_gpus": 1}],
            group_name=f"grp-{idx:03d}",
        )

    # Advance slices until we obtain a mid-discovery continuation.
    cont: RankedContinuation | None = None
    for _ in range(15):
        res1 = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=1,
            evaluator=lambda _b, _e: "select",
            continuation=cont,
            budget=SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=8, operation_hard_limit=16)),
            max_continuation_bytes=4096,
        )
        assert res1["status"] == "budget_reached"
        cont = RankedContinuation.from_dict(_freeze(json.loads(json.dumps(res1["continuation"].to_dict()))))
        if cont.discovery_after_owner is not None:
            break
    assert cont is not None and cont.discovery_after_owner is not None

    # Mutate a Group mid-scan and insert a higher-priority task in an already-scanned owner.
    gdoc = read_group(cfg.shared_root, "grp-001")
    gdoc["group"]["dispatch_epoch"] = int(gdoc["group"].get("dispatch_epoch", 0)) + 1
    gdoc["meta"]["revision"] = int(gdoc["meta"].get("revision", 0)) + 1
    atomic_replace(shared_paths(cfg.shared_root)["groups"] / "grp-001.json", gdoc)
    apply_batch_ready_v3_mutations(
        cfg,
        [
            BucketMutation(
                task_id="task-urgent",
                old_bucket_key=None,
                new_bucket=BucketAddress(
                    owner_key="group.grp-001",
                    eligibility_key="pool",
                    lane="gpu",
                    width=1,
                ),
                new_entry=BucketEntry(
                    queue_rank=-5,
                    task_id="task-urgent",
                    ready_gen=1,
                ),
            )
        ],
    )

    # Resuming with stale continuation must detect invalidation and select the new urgent task.
    selected_tid: str | None = None
    cur_cont: RankedContinuation | None = cont
    for _ in range(20):
        res = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=1,
            evaluator=lambda _b, _e: "select",
            continuation=cur_cont,
            budget=SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=8, operation_hard_limit=24)),
            max_continuation_bytes=4096,
        )
        if res["status"] == "selected":
            selected_tid = res["selected"][1].task_id
            break
        assert res["status"] == "budget_reached"
        cur_cont = RankedContinuation.from_dict(_freeze(json.loads(json.dumps(res["continuation"].to_dict()))))

    assert selected_tid == "task-urgent"


def test_ondisk_dependency_continuation_resumes_at_exact_candidate_and_prerequisite(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path)
    parent_id = submit_specs(
        cfg,
        [{"command": ["echo", "p"], "requested_gpus": 1}],
        group_name="grp-a",
    )[0].task_id
    child_id = submit_specs(
        cfg,
        [{"command": ["echo", "c"], "requested_gpus": 1}],
        group_name="grp-b",
    )[0].task_id

    dep_state: dict[str, Any] = {"resume_task_id": None, "resume_index": 0, "paused_index": 0}
    calls: list[tuple[str, str | None, int]] = []

    def evaluator(_bucket: Any, entry: BucketEntry) -> str:
        calls.append((entry.task_id, dep_state.get("resume_task_id"), int(dep_state.get("resume_index", 0))))
        if entry.task_id == parent_id:
            return "skip"
        if dep_state.get("resume_task_id") == child_id and int(dep_state.get("resume_index", 0)) == 3:
            return "select"
        dep_state["paused_index"] = 3
        return "budget_reached"

    res1 = bounded_first_fit_scan(
        cfg,
        machine_name="g1",
        lane="gpu",
        max_width=1,
        evaluator=evaluator,
        continuation=None,
        budget=SliceBudget(),
        dep_state=dep_state,
        max_continuation_bytes=16384,
    )
    assert res1["status"] == "budget_reached"
    cont1 = RankedContinuation.from_dict(_freeze(json.loads(json.dumps(res1["continuation"].to_dict()))))
    assert cont1.dependency_task_id == child_id
    assert cont1.dependency_after_index == 3

    dep_state2: dict[str, Any] = {
        "resume_task_id": cont1.dependency_task_id,
        "resume_index": cont1.dependency_after_index,
        "paused_index": 0,
    }

    def evaluator2(_bucket: Any, entry: BucketEntry) -> str:
        calls.append((entry.task_id, dep_state2.get("resume_task_id"), int(dep_state2.get("resume_index", 0))))
        if entry.task_id == child_id and dep_state2.get("resume_index") == 3:
            return "select"
        return "skip"

    res2 = bounded_first_fit_scan(
        cfg,
        machine_name="g1",
        lane="gpu",
        max_width=1,
        evaluator=evaluator2,
        continuation=cont1,
        budget=SliceBudget(),
        dep_state=dep_state2,
        max_continuation_bytes=16384,
    )
    assert res2["status"] == "selected"
    assert res2["selected"][1].task_id == child_id
    assert calls[-1] == (child_id, child_id, 3)
