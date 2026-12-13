"""End-to-end integration tests for Round-3 Card A ready_v3 fixes (P0-3..P0-8, P1-2..P1-9, P2-1)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.agent.project_io.fence import ExecutorEpochFenced
from qqtools.plugins.qexp.agent.project_io.protocol.scheduler import validate_ready_index_build_evidence
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
from qqtools.plugins.qexp.runtime.paths import (
    group_path,
    machine_path,
    machine_registration_path,
    shared_paths,
    submission_path,
    task_path,
)
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_CAPABILITY,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MAX_SUBSETS_PER_OWNER,
    BucketEntry,
    ReadyV3StorageError,
    advance_ranked_ready_index_build,
    apply_task_ready_v3_update,
    bounded_first_fit_scan,
    capture_ready_v3_witness,
    compact_bucket_stale_entries,
    compute_task_relative_position,
    ensure_ready_v3_initialized,
    has_dirty_markers,
    list_dirty_markers,
    list_matching_buckets,
    read_bucket_page,
    read_owner_manifest,
    read_owner_subsets,
    read_ready_v3_owners,
    read_ready_v3_state,
    ready_v3_bucket_page_path,
    ready_v3_dirty_marker_path,
    ready_v3_owner_manifest_path,
    ready_v3_owner_subsets_path,
    ready_v3_owners_path,
    ready_v3_state_path,
    rebuild_ready_v3,
    recover_dirty_markers,
    validate_and_stage_dirty_mutation,
    write_dirty_marker,
)
from qqtools.plugins.qexp.runtime.ready_v3.layout import bucket_address_for_task
from qqtools.plugins.qexp.runtime.ready_v3.store import _write_bucket_pages
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, new_group, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.task_queue_controls import set_task_placement
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy


def _make_project(tmp_path: Path, *, machine: str = "g1", project_id: str = "aabbccddeeff0011") -> RootConfig:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    runtime = tmp_path.resolve() / "runtime"
    cfg = RootConfig(project_root=proj, shared_root=shared, runtime_root=runtime, machine_name=machine)
    ensure_shared_layout(cfg)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    atomic_replace(
        shared_paths(shared)["project"] / "identity.json",
        {"project": {"project_id": project_id, "shared_root": str(shared)}},
    )
    assert initialize_empty_log_inventory(shared, project_id) is True
    for m in (machine, "g2"):
        atomic_replace(
            machine_path(shared, m),
            {
                "machine": {
                    "machine_name": m,
                    "project_id": project_id,
                    "shared_root": str(shared),
                    "agent_runtime": "machine",
                    "runtime_root": str(runtime),
                    "visible_gpu_ids": [0, 1],
                }
            },
        )
    atomic_replace(
        machine_registration_path(shared, machine),
        {
            "registration": {
                "version": 1,
                "project_id": project_id,
                "shared_root": str(shared),
                "machine_name": machine,
                "generation": "gen-1",
                "runtime_instance_id": "inst-1",
                "runtime_root": str(runtime),
                "state": "eligible",
                "eligibility_expires_at": "2099-01-01T00:00:00Z",
                "registered_at": utc_now(),
                "recovery_prepared": True,
            }
        },
    )
    initialize_group_authority(shared, project_id)
    initialize_index(shared)
    initialize_empty_projection(cfg)
    initialize_empty_group_service(cfg)
    initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=1)
    ensure_ready_v3_initialized(cfg)
    return cfg


def _add_group(cfg: RootConfig, name: str, *, machine: str = "g1") -> None:
    grp = new_group(name, cfg.machine_name)
    grp["group"]["dispatch_state"] = "active"
    grp["group"]["worker_set"] = {machine: new_worker_member(scheduling_role="primary", gpu_limit_gpus=None)}
    atomic_replace(group_path(cfg.shared_root, name), grp)


def _add_task(
    cfg: RootConfig,
    task_id: str,
    *,
    rank: int,
    workdir: Path,
    gpus: int = 1,
    group_name: str | None = None,
    placement_mode: str | None = None,
    placement_machines: list[str] | None = None,
    index: bool = True,
) -> TaskRecord:
    spec = TaskSpec(command=["echo", task_id], working_directory=str(workdir), requested_gpus=gpus, lane="gpu")
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        spec=spec,
        queue_rank=rank,
        group_name=group_name,
        placement_mode=placement_mode,
        placement_machines=placement_machines,
    )
    task.ready_generation = 1
    task.state["projection"] = "queued"
    atomic_replace(task_path(cfg.shared_root, task_id), task.to_dict())
    if index:
        apply_task_ready_v3_update(cfg, previous_task=None, current_task=task)
    return task


def _drain_scan_with_budget(
    cfg: RootConfig,
    *,
    evaluator,
    policy: WorkBudgetPolicy,
    max_page_reads: int = 64,
    max_evaluations: int = 64,
    max_slices: int = 64,
) -> tuple[dict, int]:
    cont = None
    for slice_idx in range(1, max_slices + 1):
        budget = SliceBudget(policy=policy)
        res = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=2,
            evaluator=evaluator,
            continuation=cont,
            max_page_reads=max_page_reads,
            max_evaluations=max_evaluations,
            compact_stale=False,
            budget=budget,
        )
        assert budget.operations_used <= policy.operation_hard_limit
        assert budget.records_used <= policy.record_hard_limit
        if res["status"] != "budget_reached":
            return res, slice_idx
        cont = res["continuation"]
        assert cont is not None
    raise AssertionError(f"Scan did not finish within {max_slices} slices (last status={res['status']!r})")


def test_p0_3_p1_8_many_groups_resumable_witness_and_discovery(tmp_path: Path) -> None:
    """P0-3 Trace A + P1-8: >=256 Group owners do not livelock witness/discovery under 256-op SliceBudget."""
    cfg = _make_project(tmp_path)
    total_groups = 270
    for idx in range(total_groups):
        gname = f"grp_{idx:03d}"
        _add_group(cfg, gname)
        # Put a task in every group so owners.json actually publishes 270 active Group owners (>=256),
        # plus a negative-rank (--front) minimum in the very last group!
        if idx == total_groups - 1:
            _add_task(cfg, f"t_front_{idx}", rank=-5, workdir=tmp_path, group_name=gname, index=False)
        else:
            _add_task(cfg, f"t_{idx:03d}", rank=100 + idx, workdir=tmp_path, group_name=gname, index=False)
    rebuild_ready_v3(cfg)

    policy = WorkBudgetPolicy(operation_hard_limit=256, record_hard_limit=64)
    # 1. Selecting global minimum (-5 in grp_269) proves pre-eval continuations do NOT skip negative ranks!
    seen: list[str] = []

    def _select_front(bucket, entry):
        seen.append(entry.task_id)
        return "select" if entry.task_id == "t_front_269" else "skip"

    sel_res, sel_slices = _drain_scan_with_budget(cfg, evaluator=_select_front, policy=policy, max_slices=20)
    assert sel_res["status"] == "selected"
    assert sel_res["selected"][1].task_id == "t_front_269"
    assert seen == ["t_front_269"]
    assert sel_slices >= 2

    # 2. Skipping everything across all 270 groups finishes cleanly with "exhausted" and post-witness
    all_seen: list[str] = []
    exh_res, exh_slices = _drain_scan_with_budget(
        cfg,
        evaluator=lambda _b, e: all_seen.append(e.task_id) or "skip",
        policy=policy,
        max_slices=20,
    )
    assert exh_res["status"] == "exhausted"
    assert exh_res["exhausted"] is True
    assert exh_res["witness"] is not None
    assert "t_front_269" in all_seen
    assert len(all_seen) == total_groups
    assert exh_slices >= 3


def test_p0_3_trace_b_overlapping_buckets_over_page_read_budget(tmp_path: Path) -> None:
    """P0-3 Trace B: >=65 buckets with overlapping page ranges make strict forward progress under max_page_reads=8."""
    cfg = _make_project(tmp_path)
    num_groups = 75
    for idx in range(num_groups):
        gname = f"ov_{idx:03d}"
        _add_group(cfg, gname)
        # Wide rank overlap in every bucket's page 0 ([idx, 1000+idx]), forcing page reads when resolving heads
        _add_task(cfg, f"low_{idx:03d}", rank=idx + 1, workdir=tmp_path, group_name=gname, index=False)
        _add_task(cfg, f"high_{idx:03d}", rank=1000 + idx, workdir=tmp_path, group_name=gname, index=False)
    rebuild_ready_v3(cfg)

    policy = WorkBudgetPolicy(operation_hard_limit=256, record_hard_limit=64)
    # 75 buckets with max_page_reads=8: Slice 1 hits page_budget_hit with 0 evaluations (last_entry=None),
    # then resolved_heads allows subsequent slices to finish cleanly and select global rank 1.
    eval_order: list[str] = []

    def _pick_first_matching(bucket, entry):
        eval_order.append(entry.task_id)
        return "select" if entry.task_id == "low_074" else "skip"

    res, slices = _drain_scan_with_budget(
        cfg,
        evaluator=_pick_first_matching,
        policy=policy,
        max_page_reads=8,
        max_evaluations=10,
        max_slices=40,
    )
    assert res["status"] == "selected"
    assert res["selected"][1].task_id == "low_074"
    assert eval_order[0] == "low_000"
    assert slices > 1

    # Also test without page_bounds (falls back cleanly with resolved_heads)
    for idx in range(num_groups):
        ok = f"group.ov_{idx:03d}"
        mp = ready_v3_owner_manifest_path(cfg.shared_root, ok)
        doc = read_json(mp)
        for bmeta in doc["manifest"]["buckets"].values():
            bmeta["page_bounds"] = None
        atomic_replace(mp, doc)

    eval_nobounds: list[str] = []
    res2, _ = _drain_scan_with_budget(
        cfg,
        evaluator=lambda _b, e: eval_nobounds.append(e.task_id) or ("select" if e.task_id == "low_005" else "skip"),
        policy=policy,
        max_page_reads=12,
        max_evaluations=10,
        max_slices=20,
    )
    assert res2["status"] == "selected"
    assert eval_nobounds[:6] == [f"low_{i:03d}" for i in range(6)]


def test_p0_4_manifest_ahead_recovery_and_escalation(tmp_path: Path) -> None:
    """P0-4: manifest ahead of owners.json recovers under dirty replay AND escalates via rebuild when un-markered."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_a")
    t1 = _add_task(cfg, "t1", rank=1, workdir=tmp_path, group_name="g_a")

    # Case 1: Crash between owner manifest write (rev 2) and owners.json write (still rev 1), with dirty marker present
    t2 = _add_task(cfg, "t2", rank=2, workdir=tmp_path, group_name="g_a")
    owner_key = "group.g_a"
    manifest_doc = read_owner_manifest(cfg.shared_root, owner_key, require_present=True)
    owners_doc = read_ready_v3_owners(cfg, require_present=True)
    # Simulate owners.json lagged at revision 1 while manifest is at revision 2
    owners_doc_lag = {
        "owners": {
            "schema_version": 1,
            "revision": int(owners_doc["revision"]) - 1,
            "entries": {
                **owners_doc["entries"],
                owner_key: {"owner_type": "group", "group_name": "g_a", "revision": int(manifest_doc["revision"]) - 1},
            },
        }
    }
    atomic_replace(ready_v3_owners_path(cfg.shared_root), owners_doc_lag)
    addr = bucket_address_for_task(t2)
    write_dirty_marker(
        cfg,
        task_ids=[t2.task_id],
        old_bucket_keys=[addr.bucket_key],
        new_bucket_keys=[addr.bucket_key],
        expected_ready_gen={t2.task_id: t2.ready_generation},
        op_id="op_manifest_ahead",
    )
    recovered = recover_dirty_markers(cfg, max_markers=10)
    assert recovered == 1
    assert not has_dirty_markers(cfg)
    assert (
        read_ready_v3_owners(cfg, require_present=True)["entries"][owner_key]["revision"]
        == read_owner_manifest(cfg.shared_root, owner_key, require_present=True)["revision"]
    )

    # Case 2: No dirty marker, manifest still ahead -> advance_ranked_ready_index_build escalates cleanly to rebuild
    cur_manifest = read_owner_manifest(cfg.shared_root, owner_key, require_present=True)
    cur_owners = read_ready_v3_owners(cfg, require_present=True)
    cur_owners["entries"][owner_key]["revision"] = int(cur_manifest["revision"]) - 1
    atomic_replace(ready_v3_owners_path(cfg.shared_root), {"owners": cur_owners})
    assert capture_ready_v3_witness(cfg) is not None  # witness alone doesn't fail on manifest rev
    ev = advance_ranked_ready_index_build(cfg)
    assert ev["state"] == "active"
    validate_ready_index_build_evidence(ev)
    assert (
        read_ready_v3_owners(cfg, require_present=True)["entries"][owner_key]["revision"]
        == read_owner_manifest(cfg.shared_root, owner_key, require_present=True)["revision"]
    )
    assert compute_task_relative_position(cfg, t1) == 1


def test_p0_5_p1_8_interrupted_rebuilding_and_bounded_rebuild_evidence(tmp_path: Path) -> None:
    """P0-5 + P1-8: Interrupted rebuilding recovers cleanly; bounded rebuild steps emit protocol-valid evidence."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_b")
    for idx in range(5):
        _add_task(cfg, f"tb_{idx}", rank=idx + 1, workdir=tmp_path, group_name="g_b", index=False)

    # Simulate crashed rebuild leaving state="rebuilding"
    atomic_replace(
        ready_v3_state_path(cfg.shared_root),
        {
            "ready_v3": {
                "schema_version": 1,
                "state": "rebuilding",
                "index_revision": 4,
                "rebuild_generation": 2,
                "updated_at": utc_now(),
            }
        },
    )

    ev1 = advance_ranked_ready_index_build(cfg, max_tasks=2)
    assert ev1["state"] == "building"
    assert ev1["phase"] == "backfill"
    assert isinstance(ev1["build_id"], str) and ev1["build_id"]
    validate_ready_index_build_evidence(ev1)

    ev2 = advance_ranked_ready_index_build(cfg, max_tasks=2)
    assert ev2["state"] == "building"
    assert ev2["build_id"] == ev1["build_id"]
    validate_ready_index_build_evidence(ev2)

    ev3 = advance_ranked_ready_index_build(cfg, max_tasks=2)
    assert ev3["state"] == "active"
    assert ev3["build_id"] is None
    assert ev3["phase"] is None
    validate_ready_index_build_evidence(ev3)
    b_rev = read_owner_manifest(cfg.shared_root, "group.g_b", require_present=True)["buckets"]["pool.gpu.1"]["revision"]
    assert len(read_bucket_page(cfg.shared_root, "group.g_b", "pool.gpu.1", 0, expected_revision=b_rev)) == 5


def test_p0_7_compaction_recovery_unrelated_bucket_and_subset_gc_order(tmp_path: Path) -> None:
    """P0-7: compaction recovery uses per-bucket revision, preserves live pages on abort, and defers subset GC."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_comp")
    # Bucket 1 (pool): live + stale
    t_live = _add_task(cfg, "c_live", rank=10, workdir=tmp_path, group_name="g_comp")
    t_stale = _add_task(cfg, "c_stale", rank=5, workdir=tmp_path, group_name="g_comp")
    # Unrelated Bucket 2 (width 2): exists on same owner
    _add_task(cfg, "c_other", rank=20, workdir=tmp_path, group_name="g_comp", gpus=2)

    owner_key = "group.g_comp"
    bname = "pool.gpu.1"
    bkey = f"{owner_key}/{bname}"
    manifest_before = read_owner_manifest(cfg.shared_root, owner_key, require_present=True)
    old_owner_rev = int(manifest_before["revision"])
    old_bmeta = manifest_before["buckets"][bname]
    old_rev = int(old_bmeta["revision"])
    old_pages = int(old_bmeta["page_count"])

    # Crash scenario: compaction wrote orphan rev=old_rev+1 pages and compaction marker with target_owner_rev=old_owner_rev+1,
    # then BEFORE recovery ran, unrelated bucket pool.gpu.2 bumped manifest["revision"] >= target_owner_rev!
    orphan_rev = old_rev + 1
    _write_bucket_pages(
        cfg.shared_root,
        owner_key,
        bname,
        [BucketEntry(queue_rank=10, task_id=t_live.task_id, ready_gen=1)],
        previous_page_count=0,
        revision=orphan_rev,
    )
    assert ready_v3_bucket_page_path(cfg.shared_root, owner_key, bname, 0, revision=old_rev).exists()
    assert ready_v3_bucket_page_path(cfg.shared_root, owner_key, bname, 0, revision=orphan_rev).exists()

    # Bump owner manifest revision via unrelated mutation on pool.gpu.2 while keeping pool.gpu.1 at old_rev
    _add_task(cfg, "c_other2", rank=30, workdir=tmp_path, group_name="g_comp", gpus=2)
    manifest_after_unrelated = read_owner_manifest(cfg.shared_root, owner_key, require_present=True)
    assert int(manifest_after_unrelated["revision"]) >= old_owner_rev + 1
    assert int(manifest_after_unrelated["buckets"][bname]["revision"]) == old_rev

    atomic_replace(
        ready_v3_dirty_marker_path(cfg.shared_root, "compact_race"),
        {
            "dirty": {
                "schema_version": 1,
                "kind": "compaction",
                "op_id": "compact_race",
                "task_ids": [],
                "old_bucket_keys": [bkey],
                "new_bucket_keys": [bkey],
                "expected_ready_gen": {},
                "bucket_key": bkey,
                "owner_key": owner_key,
                "bucket_name": bname,
                "old_revision": old_rev,
                "old_page_count": old_pages,
                "new_revision": orphan_rev,
                "new_page_count": 1,
                "target_owner_rev": old_owner_rev + 1,
                "target_index_rev": int(read_ready_v3_state(cfg)["index_revision"]) + 1,
                "created_at": utc_now(),
            }
        },
    )
    assert recover_dirty_markers(cfg, max_markers=10) == 1
    # Live old_rev page MUST still exist and orphan_rev MUST be removed!
    assert ready_v3_bucket_page_path(cfg.shared_root, owner_key, bname, 0, revision=old_rev).exists()
    assert not ready_v3_bucket_page_path(cfg.shared_root, owner_key, bname, 0, revision=orphan_rev).exists()
    assert len(read_bucket_page(cfg.shared_root, owner_key, bname, 0, expected_revision=old_rev)) == 2

    # Part 2 of P0-7: verify compact_bucket_stale_entries writes manifest BEFORE GCing subsets.json
    t_sub = _add_task(
        cfg,
        "c_sub",
        rank=25,
        workdir=tmp_path,
        group_name="g_comp",
        placement_mode="machines",
        placement_machines=["g1", "g2"],
    )
    sub_bkey = bucket_address_for_task(t_sub).bucket_key
    assert len(read_owner_subsets(cfg.shared_root, owner_key, require_present=True)["entries"]) == 1

    # Simulate crash right before manifest update inside compact_bucket_stale_entries
    orig_replace = __import__("qqtools.plugins.qexp.runtime.ready_v3.store", fromlist=["atomic_replace"]).atomic_replace

    def _crash_on_manifest(path: Path, doc: dict) -> None:
        if path.name == "manifest.json" and isinstance(doc, dict) and "manifest" in doc:
            raise RuntimeError("injected crash before manifest write")
        orig_replace(path, doc)

    with patch("qqtools.plugins.qexp.runtime.ready_v3.store.atomic_replace", side_effect=_crash_on_manifest):
        with pytest.raises(RuntimeError, match="injected crash before manifest write"):
            compact_bucket_stale_entries(cfg, sub_bkey, [(t_sub.task_id, t_sub.ready_generation)])

    # Live manifest still references subset -> subsets.json MUST NOT have been GC'd prematurely!
    subsets_after_crash = read_owner_subsets(cfg.shared_root, owner_key, require_present=True)
    assert len(subsets_after_crash["entries"]) == 1
    # Clean recovery deletes orphan compaction marker safely and keeps live subset intact
    assert recover_dirty_markers(cfg, max_markers=10) == 1
    assert len(read_owner_subsets(cfg.shared_root, owner_key, require_present=True)["entries"]) == 1

    # Now run actual compaction without fault -> subsets.json GC runs AFTER manifest/owners/state!
    assert compact_bucket_stale_entries(cfg, sub_bkey, [(t_sub.task_id, t_sub.ready_generation)]) == 1
    assert read_owner_subsets(cfg.shared_root, owner_key, require_present=True)["entries"] == {}
    _ = t_stale


def test_p0_8_missing_subset_and_missing_group_fail_closed(tmp_path: Path) -> None:
    """P0-8: missing subset definition or missing Group record fails closed instead of silently skipping."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_miss")
    _add_task(
        cfg,
        "t_sub",
        rank=1,
        workdir=tmp_path,
        group_name="g_miss",
        placement_mode="machines",
        placement_machines=["g1", "g2"],
    )

    # Corrupt subsets.json by removing entry for live bucket
    sub_path = ready_v3_owner_subsets_path(cfg.shared_root, "group.g_miss")
    atomic_replace(sub_path, {"subsets": {"schema_version": 1, "revision": 99, "entries": {}}})
    with pytest.raises(ReadyV3StorageError, match="missing or invalid subset"):
        list_matching_buckets(cfg, machine_name="g1", lane="gpu")
    scan_res = bounded_first_fit_scan(
        cfg, machine_name="g1", lane="gpu", max_width=2, evaluator=lambda _b, _e: "select"
    )
    assert scan_res["status"] == "unresolved"

    # Rebuild cleanly to fix subsets, then delete Group file -> capture_ready_v3_witness & scan must fail closed!
    rebuild_ready_v3(cfg)
    assert capture_ready_v3_witness(cfg) is not None
    group_path(cfg.shared_root, "g_miss").unlink()
    assert capture_ready_v3_witness(cfg) is None
    scan_res2 = bounded_first_fit_scan(
        cfg, machine_name="g1", lane="gpu", max_width=2, evaluator=lambda _b, _e: "select"
    )
    assert scan_res2["status"] == "unresolved"


def test_p1_2_rebuild_checks_tasks_and_mutation_fence_before_destructive_delete(tmp_path: Path) -> None:
    """P1-2: corrupt Task or mid-rebuild MutationFence aborts BEFORE shutil.rmtree(owners) or marker unlink."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_fence")
    t1 = _add_task(cfg, "t_f1", rank=1, workdir=tmp_path, group_name="g_fence")
    write_dirty_marker(
        cfg,
        task_ids=[t1.task_id],
        old_bucket_keys=[],
        new_bucket_keys=[bucket_address_for_task(t1).bucket_key],
        expected_ready_gen={t1.task_id: 1},
        op_id="op_keep_on_fence",
    )
    owners_dir = shared_paths(cfg.shared_root)["ready_v3_owners_dir"]
    manifest_file = ready_v3_owner_manifest_path(cfg.shared_root, "group.g_fence")
    marker_file = ready_v3_dirty_marker_path(cfg.shared_root, "op_keep_on_fence")

    # 1. Corrupt task record fails BEFORE owners_dir or marker removal
    corrupt_path = task_path(cfg.shared_root, "t_corrupt")
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ReadyV3StorageError):
        rebuild_ready_v3(cfg)
    assert manifest_file.exists()
    assert marker_file.exists()
    assert read_ready_v3_state(cfg)["state"] == "active"
    corrupt_path.unlink()

    # 2. Fenced right before shutil.rmtree (on 2nd fence check inside _publish_staged_rebuild) preserves owners + markers
    calls = {"n": 0}

    def _fence_on_rmtree() -> None:
        calls["n"] += 1
        # Call 1: rebuild_ready_v3 top check; Call 2: under catalog_lock; Call 3: right before rmtree(owners_dir)
        if calls["n"] >= 3:
            raise ExecutorEpochFenced("fenced before rmtree")

    with pytest.raises(ExecutorEpochFenced):
        rebuild_ready_v3(cfg, mutation_fence=_fence_on_rmtree)
    assert owners_dir.exists()
    assert manifest_file.exists()
    assert marker_file.exists()


def test_p1_3_subset_cap_last_member_replacement_and_unreadable_dirty_marker(tmp_path: Path) -> None:
    """P1-3: replacing last subset A with B (even cross-width) stays at 64; corrupt dirty marker fails closed."""
    cfg = _make_project(tmp_path)
    # Create 64 extra fake machines and give standalone 64 active subset buckets in manifest + subsets.json
    extra_machines = [f"m_{i:02d}" for i in range(65)]
    for m in extra_machines:
        atomic_replace(
            machine_path(cfg.shared_root, m),
            {
                "machine": {
                    "machine_name": m,
                    "project_id": "aabbccddeeff0011",
                    "shared_root": str(cfg.shared_root),
                    "agent_runtime": "machine",
                    "visible_gpu_ids": [0, 1],
                }
            },
        )
    _add_group(cfg, "g_subcap")
    sub_tasks: list[TaskRecord] = []
    # Build 64 distinct subsets (`g1` + `m_00`..`m_63`): subset 0 on width=2, subsets 1..63 on width=1
    for i in range(MAX_SUBSETS_PER_OWNER):
        t = _add_task(
            cfg,
            f"tsub_{i:02d}",
            rank=i + 1,
            workdir=tmp_path,
            gpus=2 if i == 0 else 1,
            placement_mode="machines",
            placement_machines=["g1", extra_machines[i]],
            index=False,
        )
        sub_tasks.append(t)
    rebuild_ready_v3(cfg)
    assert len(read_owner_subsets(cfg.shared_root, "standalone", require_present=True)["entries"]) == 64

    # Replace last member of subset 0 (which is w=2!) with brand-new subset 64 (`g1`, `m_64`, width=1!):
    # Prior code rejected when bucket key sorted or when width != target width!
    res = set_task_placement(cfg, [sub_tasks[0].task_id], mode="machines", machines=["g1", extra_machines[64]])
    assert res["counts"]["failed"] == 0
    assert len(read_owner_subsets(cfg.shared_root, "standalone", require_present=True)["entries"]) == 64

    # If subset 1 ALSO had a second live task on width=2, draining only width=1 of subset 1 MUST fail (65th subset)!
    t_dup = _add_task(
        cfg,
        "tsub_1_w2",
        rank=200,
        workdir=tmp_path,
        gpus=2,
        placement_mode="machines",
        placement_machines=["g1", extra_machines[1]],
    )
    assert t_dup.queue_rank == 200
    res_fail = set_task_placement(cfg, [sub_tasks[1].task_id], mode="machines", machines=["g1", extra_machines[0]])
    assert res_fail["counts"]["failed"] == 1

    # Corrupt dirty marker must fail closed with ReadyV3StorageError in pending dirty calculation
    bad_marker = ready_v3_dirty_marker_path(cfg.shared_root, "corrupt_pending")
    bad_marker.parent.mkdir(parents=True, exist_ok=True)
    bad_marker.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ReadyV3StorageError):
        validate_and_stage_dirty_mutation(
            cfg,
            task_ids=["t_new"],
            old_bucket_keys=[],
            new_buckets=[bucket_address_for_task(sub_tasks[0])],
            expected_ready_gen={"t_new": 1},
            op_id="op_check",
        )


def test_p1_7_advance_build_compacts_stale_prefixes_under_mutation_fence(tmp_path: Path) -> None:
    """P1-7: advance_ranked_ready_index_build requires >COMPACTION_DEAD_THRESHOLD, uses persistent cursor, and fences cleanly."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_p17")
    small_stale = [_add_task(cfg, f"sm_{i:02d}", rank=i + 1, workdir=tmp_path, group_name="g_p17") for i in range(4)]
    stale_tasks = [_add_task(cfg, f"st_{i:02d}", rank=10 + i, workdir=tmp_path, group_name="g_p17") for i in range(18)]
    live_task = _add_task(cfg, "live_99", rank=99, workdir=tmp_path, group_name="g_p17")

    # 1. <= 16 stale entries does NOT trigger churn compaction under production COMPACTION_DEAD_THRESHOLD
    for st in small_stale:
        task_path(cfg.shared_root, st.task_id).unlink()
    rev_small = read_owner_manifest(cfg.shared_root, "group.g_p17", require_present=True)["buckets"]["pool.gpu.1"][
        "revision"
    ]
    res_small = advance_ranked_ready_index_build(cfg, max_tasks=64)
    assert res_small["state"] == "active"
    assert (
        read_owner_manifest(cfg.shared_root, "group.g_p17", require_present=True)["buckets"]["pool.gpu.1"]["revision"]
        == rev_small
    )

    # 2. > 16 stale entries triggers bounded compaction under MutationFence
    for st in stale_tasks:
        task_path(cfg.shared_root, st.task_id).unlink()
    assert len(read_bucket_page(cfg.shared_root, "group.g_p17", "pool.gpu.1", 0, expected_revision=rev_small)) == 23

    def _fence() -> None:
        raise ExecutorEpochFenced("fenced during p1-7 compaction")

    with pytest.raises(ExecutorEpochFenced):
        advance_ranked_ready_index_build(cfg, mutation_fence=_fence)
    assert len(read_bucket_page(cfg.shared_root, "group.g_p17", "pool.gpu.1", 0, expected_revision=rev_small)) == 23

    res = advance_ranked_ready_index_build(cfg, max_tasks=64)
    assert res["state"] == "active"
    validate_ready_index_build_evidence(res)
    rev_after = read_owner_manifest(cfg.shared_root, "group.g_p17", require_present=True)["buckets"]["pool.gpu.1"][
        "revision"
    ]
    entries = read_bucket_page(cfg.shared_root, "group.g_p17", "pool.gpu.1", 0, expected_revision=rev_after)
    assert [e.task_id for e in entries] == [live_task.task_id]

    # 3. Persistent round-robin compaction cursor avoids starvation across >64 leading healthy owners
    cfg2 = _make_project(tmp_path / "rr_comp")
    for idx in range(70):
        gname = f"rrg_{idx:03d}"
        _add_group(cfg2, gname)
        if idx == 68:
            for s_idx in range(18):
                _add_task(
                    cfg2,
                    f"rr_stale_{s_idx:02d}",
                    rank=s_idx + 1,
                    workdir=tmp_path,
                    group_name=gname,
                    index=False,
                )
        _add_task(cfg2, f"rr_live_{idx:03d}", rank=100 + idx, workdir=tmp_path, group_name=gname, index=False)
    rebuild_ready_v3(cfg2)
    for s_idx in range(18):
        task_path(cfg2.shared_root, f"rr_stale_{s_idx:02d}").unlink()

    # Slice 1 with max_tasks=64 inspects rrg_000..rrg_063 (1 live entry each); Slice 2 resumes at rrg_064 & compacts rrg_068!
    advance_ranked_ready_index_build(cfg2, max_tasks=64)
    assert (
        len(
            read_bucket_page(
                cfg2.shared_root,
                "group.rrg_068",
                "pool.gpu.1",
                0,
                expected_revision=read_owner_manifest(cfg2.shared_root, "group.rrg_068", require_present=True)[
                    "buckets"
                ]["pool.gpu.1"]["revision"],
            )
        )
        == 19
    )
    advance_ranked_ready_index_build(cfg2, max_tasks=64)
    rev_68 = read_owner_manifest(cfg2.shared_root, "group.rrg_068", require_present=True)["buckets"]["pool.gpu.1"][
        "revision"
    ]
    entries_68 = read_bucket_page(cfg2.shared_root, "group.rrg_068", "pool.gpu.1", 0, expected_revision=rev_68)
    assert [e.task_id for e in entries_68] == ["rr_live_068"]


def test_p0_5_stranded_dirty_state_escalates_and_never_returns_dirty(tmp_path: Path) -> None:
    """P0-5: stranded state='dirty' (with or without dirty markers) escalates to rebuild and never returns 'dirty'."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_dirty")
    t1 = _add_task(cfg, "td_1", rank=1, workdir=tmp_path, group_name="g_dirty", index=False)
    atomic_replace(
        ready_v3_state_path(cfg.shared_root),
        {
            "ready_v3": {
                "schema_version": 1,
                "state": "dirty",
                "index_revision": 7,
                "rebuild_generation": 1,
                "updated_at": utc_now(),
            }
        },
    )
    ev = advance_ranked_ready_index_build(cfg, max_tasks=64)
    assert ev["state"] == "active"
    validate_ready_index_build_evidence(ev)
    assert read_ready_v3_state(cfg)["state"] == "active"
    assert compute_task_relative_position(cfg, t1) == 1

    # Also test state='dirty' with a skipped committing submission marker
    sub_id = "sub_dirty_committing"
    atomic_replace(submission_path(cfg.shared_root, sub_id), {"submission": {"op_id": sub_id, "state": "committing"}})
    write_dirty_marker(
        cfg,
        task_ids=["t_uncommitted"],
        old_bucket_keys=[],
        new_bucket_keys=[],
        expected_ready_gen={},
        op_id="op_dirty_stuck",
        submission_op_id=sub_id,
    )
    atomic_replace(
        ready_v3_state_path(cfg.shared_root),
        {
            "ready_v3": {
                "schema_version": 1,
                "state": "dirty",
                "index_revision": 9,
                "rebuild_generation": 2,
                "updated_at": utc_now(),
            }
        },
    )
    ev2 = advance_ranked_ready_index_build(cfg, max_tasks=64)
    assert ev2["state"] == "active"
    validate_ready_index_build_evidence(ev2)


def test_p0_group_worker_mutation_advances_activation_watermark(tmp_path: Path) -> None:
    """P0 cross-card: ranked Group worker mutations advance activation checkpoint and invalidate quiescence/continuations."""
    from qqtools.plugins.qexp.commands.group import change_worker, create_group
    from qqtools.plugins.qexp.runtime.locks import group_record_writer_lock, schema_writer_lock
    from qqtools.plugins.qexp.runtime.project_activation import read_activation_watermark
    from qqtools.plugins.qexp.runtime.worker_removal import _publish_group
    from qqtools.plugins.qexp.scheduling.ranked_dispatch import probe_ranked_quiescence

    cfg = _make_project(tmp_path)
    create_group(cfg, "g_wm")
    change_worker(cfg, "g_wm", "g1", "add", role="primary")

    # Machine g2 is quiescent while not yet in g_wm; queued pool task waits on g_wm
    t_pool = _add_task(cfg, "tp_wm", rank=1, workdir=tmp_path, group_name="g_wm")
    wm1 = read_activation_watermark(cfg.shared_root)
    assert wm1 is not None

    q_before = probe_ranked_quiescence(cfg, machine_name="g2", operation_kind="quiescence_probe")
    assert q_before["state"] == "quiescent"
    assert q_before["witness"]["activation_sequence"] == wm1[1]

    # Build a multi-slice continuation at wm1
    _add_task(cfg, "tp_wm2", rank=2, workdir=tmp_path, group_name="g_wm")
    s1 = bounded_first_fit_scan(
        cfg,
        machine_name="g1",
        lane="gpu",
        max_width=2,
        evaluator=lambda _b, _e: "skip",
        max_evaluations=1,
        compact_stale=False,
    )
    assert s1["status"] == "budget_reached"
    cont = s1["continuation"]
    assert cont is not None and cont.activation_sequence == wm1[1]

    # Adding g2 via change_worker MUST advance activation watermark & invalidate continuation/quiescence!
    change_worker(cfg, "g_wm", "g2", "add", role="primary")
    wm2 = read_activation_watermark(cfg.shared_root)
    assert wm2 is not None and wm2[1] > wm1[1]

    seen_after: list[str] = []
    s2 = bounded_first_fit_scan(
        cfg,
        machine_name="g1",
        lane="gpu",
        max_width=2,
        evaluator=lambda _b, e: seen_after.append(e.task_id) or "skip",
        continuation=cont,
        compact_stale=False,
    )
    assert s2["status"] == "exhausted"
    # Restarted from rank 1 (t_pool) rather than continuing past tp_wm!
    assert seen_after == [t_pool.task_id, "tp_wm2"]

    q_after = probe_ranked_quiescence(cfg, machine_name="g2", operation_kind="quiescence_probe")
    assert q_after["state"] == "active"

    # worker_removal._publish_group MUST also advance activation watermark on worker_set mutations
    with schema_writer_lock(cfg), group_record_writer_lock(cfg, "g_wm"):
        gdoc = read_json(group_path(cfg.shared_root, "g_wm"))
        prev_workers = {k: dict(v) for k, v in gdoc["group"]["worker_set"].items()}
        gdoc["group"]["worker_set"]["g2"]["state"] = "draining"
        _publish_group(cfg, gdoc, prev_workers, activity_worker="g2")
    wm3 = read_activation_watermark(cfg.shared_root)
    assert wm3 is not None and wm3[1] > wm2[1]


def test_p1_9_dirty_marker_digest_guard_and_round_robin_cursor(tmp_path: Path) -> None:
    """P1-9: mutated marker digest skips safely; retained unrecoverable markers do not starve later markers."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_rr")

    # 1. Retained unrecoverable markers (`001`, `002`) with committing submission + valid marker `003` (`t3`)
    sub_id = "sub_uncommitted"
    atomic_replace(submission_path(cfg.shared_root, sub_id), {"submission": {"op_id": sub_id, "state": "committing"}})
    t3 = _add_task(cfg, "t_rr3", rank=3, workdir=tmp_path, group_name="g_rr", index=False)
    bkey_t3 = bucket_address_for_task(t3).bucket_key

    write_dirty_marker(
        cfg,
        task_ids=["t_missing_task"],
        old_bucket_keys=[],
        new_bucket_keys=[],
        expected_ready_gen={},
        op_id="001_stuck_a",
        submission_op_id=sub_id,
    )
    write_dirty_marker(
        cfg,
        task_ids=["t_missing_task2"],
        old_bucket_keys=[],
        new_bucket_keys=[],
        expected_ready_gen={},
        op_id="002_stuck_b",
        submission_op_id=sub_id,
    )
    write_dirty_marker(
        cfg,
        task_ids=[t3.task_id],
        old_bucket_keys=[],
        new_bucket_keys=[bkey_t3],
        expected_ready_gen={t3.task_id: 1},
        op_id="003_valid_c",
    )

    # With max_markers=1: calls 1 & 2 inspect 001 & 002 (0 reconciled), call 3 reaches 003 and reconciles t3!
    assert recover_dirty_markers(cfg, max_markers=1) == 0
    assert recover_dirty_markers(cfg, max_markers=1) == 0
    assert recover_dirty_markers(cfg, max_markers=1) == 1
    assert [m.name for m in list_dirty_markers(cfg)] == ["001_stuck_a.json", "002_stuck_b.json"]
    rr_rev = read_owner_manifest(cfg.shared_root, "group.g_rr", require_present=True)["buckets"]["pool.gpu.1"][
        "revision"
    ]
    assert (
        read_bucket_page(cfg.shared_root, "group.g_rr", "pool.gpu.1", 0, expected_revision=rr_rev)[0].task_id == "t_rr3"
    )

    # 2. Mutated marker content between Phase 1 read and Phase 2 lock acquisition is detected via digest check
    t4 = _add_task(cfg, "t_rr4", rank=4, workdir=tmp_path, group_name="g_rr", index=False)
    write_dirty_marker(
        cfg,
        task_ids=[t4.task_id],
        old_bucket_keys=[],
        new_bucket_keys=[bucket_address_for_task(t4).bucket_key],
        expected_ready_gen={t4.task_id: 1},
        op_id="004_mutated",
    )
    m4_path = ready_v3_dirty_marker_path(cfg.shared_root, "004_mutated")
    orig_read_json = read_json
    mutated_once = {"done": False}

    def _mutate_between_phases(path: Path) -> dict:
        doc = orig_read_json(path)
        if path == m4_path and not mutated_once["done"]:
            mutated_once["done"] = True
            # Replace dirty payload under Phase-2 lock check with another valid bucket key
            atomic_replace(
                m4_path,
                {
                    "dirty": {
                        **doc["dirty"],
                        "task_ids": ["t_rr4"],
                        "old_bucket_keys": [bucket_address_for_task(t4).bucket_key],
                    }
                },
            )
        return doc

    with patch("qqtools.plugins.qexp.runtime.ready_v3.store.read_json", side_effect=_mutate_between_phases):
        # Drain past 001 and 002 first if needed, using max_markers=10
        reconciled_mut = recover_dirty_markers(cfg, max_markers=10)
        assert reconciled_mut == 0  # skipped safely on digest mismatch!
        assert m4_path.exists()

    # Next clean recovery with stable digest reconciles 004_mutated properly
    assert recover_dirty_markers(cfg, max_markers=10) == 1
    assert not m4_path.exists()


def test_p2_1_relative_position_witness_page_availability_and_self_match(tmp_path: Path) -> None:
    """P2-1: compute_task_relative_position validates pre/post witness, page availability, and exact self entry."""
    cfg = _make_project(tmp_path)
    _add_group(cfg, "g_pos")
    # Write 2 explicit pages in group.g_pos/pool.gpu.1 using page_bounds
    t1 = _add_task(cfg, "tp1", rank=1, workdir=tmp_path, group_name="g_pos", index=False)
    t2 = _add_task(cfg, "tp2", rank=2, workdir=tmp_path, group_name="g_pos", index=False)
    rebuild_ready_v3(cfg)

    owner_key = "group.g_pos"
    bname = "pool.gpu.1"
    mpath = ready_v3_owner_manifest_path(cfg.shared_root, owner_key)
    # Write 2 single-entry pages manually at revision=5 so page 0 is counted purely via page_bounds for tp2
    p0 = ready_v3_bucket_page_path(cfg.shared_root, owner_key, bname, 0, revision=5)
    p1 = ready_v3_bucket_page_path(cfg.shared_root, owner_key, bname, 1, revision=5)
    bkey_pos = f"{owner_key}/{bname}"
    atomic_replace(
        p0,
        {
            "page": {
                "schema_version": 1,
                "bucket_key": bkey_pos,
                "page_index": 0,
                "revision": 5,
                "entries": [{"queue_rank": 1, "task_id": "tp1", "ready_gen": 1}],
            }
        },
    )
    atomic_replace(
        p1,
        {
            "page": {
                "schema_version": 1,
                "bucket_key": bkey_pos,
                "page_index": 1,
                "revision": 5,
                "entries": [{"queue_rank": 2, "task_id": "tp2", "ready_gen": 1}],
            }
        },
    )
    mdoc = read_json(mpath)
    mdoc["manifest"]["revision"] = 5
    mdoc["manifest"]["buckets"][bname]["revision"] = 5
    mdoc["manifest"]["buckets"][bname]["page_count"] = 2
    mdoc["manifest"]["buckets"][bname]["entry_count"] = 2
    mdoc["manifest"]["buckets"][bname]["page_bounds"] = [
        {"min_rank": 1, "min_task_id": "tp1", "max_rank": 1, "max_task_id": "tp1", "entry_count": 1},
        {"min_rank": 2, "min_task_id": "tp2", "max_rank": 2, "max_task_id": "tp2", "entry_count": 1},
    ]
    atomic_replace(mpath, mdoc)
    odoc = read_json(ready_v3_owners_path(cfg.shared_root))
    odoc["owners"]["entries"][owner_key]["revision"] = 5
    atomic_replace(ready_v3_owners_path(cfg.shared_root), odoc)

    assert compute_task_relative_position(cfg, t2, max_page_reads=2) == 2
    # max_page_reads=1 cannot verify BOTH skipped page 0 and target page 1 -> "unknown"
    assert compute_task_relative_position(cfg, t2, max_page_reads=1) == "unknown"

    # Corrupt self entry ready_gen on page 1 -> must fail closed as "unknown"
    atomic_replace(
        p1,
        {
            "page": {
                "schema_version": 1,
                "bucket_key": bkey_pos,
                "page_index": 1,
                "revision": 5,
                "entries": [{"queue_rank": 2, "task_id": "tp2", "ready_gen": 99}],
            }
        },
    )
    assert compute_task_relative_position(cfg, t2) == "unknown"
    atomic_replace(
        p1,
        {
            "page": {
                "schema_version": 1,
                "bucket_key": bkey_pos,
                "page_index": 1,
                "revision": 5,
                "entries": [{"queue_rank": 2, "task_id": "tp2", "ready_gen": 1}],
            }
        },
    )
    assert compute_task_relative_position(cfg, t2) == 2

    # Missing skipped page 0 -> must fail closed as "unknown"
    p0.unlink()
    assert compute_task_relative_position(cfg, t2) == "unknown"
    _ = t1
