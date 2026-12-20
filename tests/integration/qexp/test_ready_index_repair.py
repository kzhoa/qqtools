from __future__ import annotations

from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.doctor import repair_metadata, verify_integrity
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.ready_v3 import (
    ReadyIndex,
    bucket_address_for_task,
    read_ready_v3_state,
    ready_v3_owners_path,
    ready_v3_state_path,
    retire_task_ready_v3_from_buckets,
    verify_ranked_bucket_membership,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling.ranked_dispatch import observe_ranked_candidate

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _finish_repair(cfg) -> dict:
    """Drive the public bounded repair contract to completion/intervention."""
    for _ in range(512):
        result = repair_metadata(cfg, reservation_runtime_root=cfg.runtime_root)
        if result["complete"] or result["outcome"] == "blocked":
            return result
    raise AssertionError("bounded repair did not converge within 512 slices")


def test_doctor_reports_and_repairs_missing_indexed_task(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "repair"], task_id="repartas7abb", working_dir=tmp_path)
    retire_task_ready_v3_from_buckets(cfg, load_task(cfg, task.task_id))

    verification = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    repaired = _finish_repair(cfg)
    current = load_task(cfg, task.task_id)

    assert any(issue["code"] == "ready_v3_task_missing" for issue in verification["issues"])
    assert repaired["ready_v3"]["state"] == "active"
    assert "ready_v3_task_missing" in repaired["prior_degraded_reasons"]
    assert verify_ranked_bucket_membership(
        cfg,
        bucket_address_for_task(current).bucket_key,
        task_id=current.task_id,
        queue_rank=int(current.queue_rank),
        ready_gen=int(current.ready_generation),
    )
    obs = observe_ranked_candidate(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        admission_role="primary",
        free_capacity=1,
    )
    assert obs["outcome"] == "candidate"
    assert obs["candidate"]["task_id"] == current.task_id


def test_doctor_rebuilds_corrupt_catalog_from_task_truth(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    task = submit(cfg, ["echo", "repair"], task_id="catagtas4c43", working_dir=tmp_path)
    atomic_replace(ready_v3_owners_path(cfg.shared_root), {"corrupt": {}})

    verification = verify_integrity(cfg, reservation_runtime_root=cfg.runtime_root)
    repaired = _finish_repair(cfg)
    current = load_task(cfg, task.task_id)

    assert any(issue["code"] == "ready_v3_owners_corrupt" for issue in verification["issues"])
    assert repaired["ready_v3"]["state"] == "active"
    assert "ready_v3_owners_corrupt" in repaired["prior_degraded_reasons"]
    assert verify_ranked_bucket_membership(
        cfg,
        bucket_address_for_task(current).bucket_key,
        task_id=current.task_id,
        queue_rank=int(current.queue_rank),
        ready_gen=int(current.ready_generation),
    )
    obs = observe_ranked_candidate(
        cfg,
        machine_name="gpu-1",
        lane="gpu",
        admission_role="primary",
        free_capacity=1,
    )
    assert obs["outcome"] == "candidate"
    assert obs["candidate"]["task_id"] == current.task_id


def test_corrupt_task_truth_is_visible_and_blocks_ready_v3_repair(tmp_path: Path) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    state_path = ready_v3_state_path(cfg.shared_root)
    original = read_json(state_path)
    original["ready_v3"]["state"] = "invalid_state_token"
    atomic_replace(state_path, original)
    corrupt_task = shared_paths(cfg.shared_root)["tasks"] / "corrupt00001.json"
    corrupt_task.write_text("{corrupt", encoding="utf-8")

    assert read_ready_v3_state(cfg) is None
    finding_codes = {finding.code for finding in ReadyIndex(cfg).inspect_health()}
    assert "ready_v3_state_corrupt" in finding_codes
    assert "task_record_corrupt" in finding_codes

    repaired = _finish_repair(cfg)

    assert repaired["outcome"] == "blocked"
    assert "rank_authority" in repaired["blocked"]
    assert repaired["failure"]["code"] == "task_record_corrupt"
    assert repaired["failure"]["phase"] == "rank_authority"
    assert read_json(state_path)["ready_v3"]["state"] == "invalid_state_token"
