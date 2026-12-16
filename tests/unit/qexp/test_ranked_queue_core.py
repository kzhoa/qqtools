"""Unit tests for ranked-queue-v1 core scheduling contract, ready_v3 index, controls, and Invariant 2."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import _evaluate_primary_candidate_pure
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.paths import group_path, shared_paths, submission_path, task_path
from qqtools.plugins.qexp.runtime.project_activation import activation_pending_path, publish_project_activation
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    SUPPORTED_REQUIRED_CAPABILITIES,
    UnsupportedFormatError,
    is_ranked_queue_project,
    schema_version_path,
    validate_project_format,
    validate_project_schema,
    validate_project_schema_for_activation,
)
from qqtools.plugins.qexp.runtime.rank_authority import (
    allocate_back,
    allocate_front,
    initialize_rank_authority,
    read_rank_authority,
    repair_rank_authority,
)
from qqtools.plugins.qexp.runtime.ready_v3 import (
    BucketEntry,
    BucketMutation,
    RankedContinuation,
    apply_batch_ready_v3_mutations,
    apply_task_ready_v3_update,
    bucket_address_for_task,
    capture_ready_v3_witness,
    compact_bucket_stale_entries,
    ensure_ready_v3_initialized,
    has_dirty_markers,
    list_matching_buckets,
    read_owner_manifest,
    read_owner_subsets,
    read_ready_v3_state,
    rebuild_ready_v3,
    recover_dirty_markers,
    write_dirty_marker,
)
from qqtools.plugins.qexp.runtime.records import (
    TaskRecord,
    TaskSpec,
    new_group,
    new_worker_member,
    utc_now,
    validate_task_record_for_project,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission_plan import normalize_submission_request
from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks, pause_tasks, resume_tasks, set_task_placement
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.grants import PrimaryEmptinessProof
from qqtools.plugins.qexp.scheduling.ranked_dispatch import (
    observe_ranked_candidate,
    probe_ranked_primary_demand,
    probe_ranked_quiescence,
    verify_ranked_primary_emptiness,
)


def _make_ranked_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "runtime"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    cfg = RootConfig(
        project_root=project_root, shared_root=shared_root, runtime_root=runtime_root, machine_name=machine
    )
    ensure_shared_layout(cfg)
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": ["task-events-v2", RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    atomic_replace(
        shared_paths(shared_root)["project"] / "identity.json",
        {"project": {"project_id": "0123456789abcdef", "shared_root": str(shared_root)}},
    )
    initialize_group_authority(shared_root, "0123456789abcdef")
    from qqtools.plugins.qexp.runtime.group_working_set import initialize_index

    initialize_index(shared_root)
    initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=0)
    ensure_ready_v3_initialized(cfg)
    return cfg


def _add_group(cfg: RootConfig, name: str, workers: dict[str, tuple[str, int | None]], *, paused: bool = False) -> None:
    group = new_group(name, cfg.machine_name)
    group["group"]["dispatch_state"] = "paused" if paused else "active"
    group["group"]["worker_set"] = {
        m: new_worker_member(scheduling_role=role, gpu_limit_gpus=limit) for m, (role, limit) in workers.items()
    }
    atomic_replace(group_path(cfg.shared_root, name), group)


def _add_ranked_task(
    cfg: RootConfig,
    task_id: str,
    *,
    rank: int,
    workdir: Path,
    gpus: int = 1,
    cpus: int | None = None,
    group_name: str | None = None,
    placement_mode: str | None = None,
    placement_machines: list[str] | None = None,
    depends_on: list[str] | None = None,
    paused: bool = False,
    gather: dict | None = None,
    phase: str = "queued",
) -> TaskRecord:
    spec = (
        TaskSpec(
            command=["echo", task_id], working_directory=str(workdir), requested_gpus=0, requested_cpus=cpus, lane="cpu"
        )
        if cpus is not None
        else TaskSpec(command=["echo", task_id], working_directory=str(workdir), requested_gpus=gpus, lane="gpu")
    )
    sub_op_id = f"sub_{task_id}"
    atomic_replace(
        submission_path(cfg.shared_root, sub_op_id),
        {"submission": {"operation_id": sub_op_id, "state": "committed", "resolved_context": {"task_ids": [task_id]}}},
    )
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        spec=spec,
        queue_rank=rank,
        group_name=group_name,
        placement_mode=placement_mode,
        placement_machines=placement_machines,
        depends_on_task_ids=depends_on,
        paused=paused,
        gather=gather,
    )
    task.submission_operation_id = sub_op_id
    task.ready_generation = 1
    task.state["projection"] = phase
    atomic_replace(task_path(cfg.shared_root, task_id), task.to_dict())
    if phase == "queued" and not paused:
        apply_task_ready_v3_update(cfg, previous_task=None, current_task=task)
    return task


# ---------------------------------------------------------------------------
# Step 1: Capability, TaskRecord closed-union validation, Rank Authority
# ---------------------------------------------------------------------------


def test_capability_fence_and_contradictory_schema_rejected(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    validate_project_format(cfg)
    assert is_ranked_queue_project(cfg)

    # Activating fence must be rejected by ordinary validate_project_format
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [RANKED_QUEUE_ACTIVATING_FENCE],
            }
        },
    )
    with pytest.raises(UnsupportedFormatError, match="ranked-queue-activating-v1"):
        validate_project_format(cfg)
    assert (
        validate_project_schema_for_activation(
            {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [RANKED_QUEUE_ACTIVATING_FENCE],
            }
        )
        == "activating"
    )

    # Contradictory both capabilities must be rejected everywhere
    contradictory = {
        "name": "qexp-runtime",
        "version": PROJECT_FORMAT_VERSION,
        "minimum_reader_version": PROJECT_FORMAT_VERSION,
        "created_at": utc_now(),
        "required_capabilities": [RANKED_QUEUE_ACTIVATING_FENCE, RANKED_QUEUE_CAPABILITY],
    }
    with pytest.raises(UnsupportedFormatError, match="Contradictory"):
        validate_project_schema_for_activation(contradictory)


def test_task_record_closed_union_dual_shape_validation(tmp_path: Path) -> None:
    spec = TaskSpec(command=["echo", "ok"], working_directory=str(tmp_path), requested_gpus=1)
    ranked = TaskRecord.new_ranked(task_id="ranked000001", machine="g1", spec=spec, queue_rank=1)
    legacy_raw = ranked.to_dict()
    legacy_raw["task"]["task_id"] = "legacy000001"
    legacy_raw["task"].pop("placement")
    legacy_raw["task"].pop("scheduling")
    legacy_raw["task"]["placement_policy"] = {
        "home_machine": "g1",
        "sharing_mode": "private",
        "fallback_constraint": "group",
        "offer_after_seconds": None,
    }
    legacy_raw["task"]["placement_runtime"] = {
        "queue_scope": "home",
        "offer_eligible_at": None,
        "offer_clock_evidence": None,
    }
    legacy = TaskRecord.from_dict(legacy_raw, allow_legacy_non_terminal=True)

    # Context-aware validation
    validate_task_record_for_project(legacy, ranked_queue=False)
    validate_task_record_for_project(ranked, ranked_queue=True)

    with pytest.raises(ValueError, match="legacy cursor_v1 Project"):
        validate_task_record_for_project(ranked, ranked_queue=False)

    with pytest.raises(ValueError, match="legacy cursor_v1 non-terminal"):
        validate_task_record_for_project(legacy, ranked_queue=True)

    # Legacy terminal Task decodes into Fork B+ placement and is directly readable on ranked-queue-v1
    legacy_raw["task"]["state"]["projection"] = "succeeded"
    legacy_terminal = TaskRecord.from_dict(legacy_raw)
    validate_task_record_for_project(legacy_terminal, ranked_queue=True)

    # Mixed-shape rejected on from_dict
    mixed = ranked.to_dict()
    mixed["task"]["placement_policy"] = legacy.placement_policy
    with pytest.raises(ValueError, match="invalid or mixed"):
        TaskRecord.from_dict(mixed)


def test_rank_authority_signed_order_and_exclusive_repair(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path)
    assert allocate_back(cfg, 3) == [1, 2, 3]
    assert allocate_front(cfg, 2) == [-2, -1]
    assert allocate_front(cfg, 10) == list(range(-12, -2))
    auth = read_rank_authority(cfg)
    assert auth["min_rank"] == -12
    assert auth["max_rank"] == 3

    # Create a Task at rank 50 and a committing submission with allocated_ranks [-25, -24]
    _add_ranked_task(cfg, "t_high", rank=50, workdir=tmp_path)
    atomic_replace(
        submission_path(cfg.shared_root, "sub_committing"),
        {"submission": {"state": "committing", "commit_plan": {"allocated_ranks": [-25, -24]}}},
    )

    # Corrupt rank-authority.json and verify exclusive schema_lock repair recovers true extrema
    (shared_paths(cfg.shared_root)["rank_authority"]).write_text("CORRUPT", encoding="utf-8")
    repaired = repair_rank_authority(cfg)
    assert repaired["min_rank"] == -25
    assert repaired["max_rank"] == 50
    assert allocate_back(cfg, 1) == [51]
    assert allocate_front(cfg, 1) == [-26]


# ---------------------------------------------------------------------------
# Category 1: Overnight & ordering (§6.3)
# ---------------------------------------------------------------------------


def test_overnight_k_probes_overtakes_queued_l3_on_dependency_success(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    # K-s233 is running at rank 1
    k_s233 = _add_ranked_task(cfg, "k_s233", rank=1, workdir=tmp_path, phase="running")
    # 20 L3 seeds queued at ranks 2..21
    for idx in range(2, 22):
        _add_ranked_task(cfg, f"l3_seed_{idx:02d}", rank=idx, workdir=tmp_path)
    # K-Probes submitted with --depends-on k_s233 --front gets rank -1
    _add_ranked_task(cfg, "k_probe_1", rank=-1, workdir=tmp_path, depends_on=["k_s233"])

    # While k_s233 is running, k_probe_1 is skipped and l3_seed_02 is selected
    obs1 = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs1["outcome"] == "candidate"
    assert obs1["candidate"]["task_id"] == "l3_seed_02"

    # Once k_s233 succeeds, k_probe_1 (rank -1) immediately overtakes remaining L3 seeds!
    k_s233.state["projection"] = "succeeded"
    save_task(cfg, k_s233)
    obs2 = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs2["outcome"] == "candidate"
    assert obs2["candidate"]["task_id"] == "k_probe_1"


def test_ordered_block_move_pause_resume_placement_preserve_invariants(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service

    cfg = _make_ranked_project(tmp_path, machine="g1")
    initialize_empty_group_service(cfg)
    _add_group(cfg, "gA", {"g1": ("primary", None), "g2": ("primary", None)})
    for idx, tid in enumerate(["tA", "tB", "tC", "tD"], start=1):
        _add_ranked_task(cfg, tid, rank=idx, workdir=tmp_path, group_name="gA", placement_mode="group")
    initialize_rank_authority(cfg, min_rank=0, max_rank=4, revision=1)

    # Ordered-block move [tC, tB, tD] --front preserves [tC, tB, tD] order ahead of tA
    res = move_tasks(cfg, ["tC", "tB", "tD"], position="front")
    assert res["counts"] == {"accepted": 3, "skipped": 0, "failed": 0}
    ranks = {tid: load_task(cfg, tid).queue_rank for tid in ["tC", "tB", "tD", "tA"]}
    assert ranks["tC"] < ranks["tB"] < ranks["tD"] < ranks["tA"]

    # Pause preserves rank, sets state.reason == "task_paused", keeps phase == "queued"
    p_res = pause_tasks(cfg, ["tC"])
    assert p_res["counts"]["accepted"] == 1
    tC = load_task(cfg, "tC")
    assert tC.is_paused is True
    assert tC.state["projection"] == "queued"
    assert tC.state["reason"] == "task_paused"
    assert tC.queue_rank == ranks["tC"]
    # Already-paused is skipped
    assert pause_tasks(cfg, ["tC"])["counts"]["skipped"] == 1

    # Next observe skips paused tC and selects tB
    obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs["candidate"]["task_id"] == "tB"

    # Retargeting tC preserves rank
    pl_res = set_task_placement(cfg, ["tC"], mode="machines", machines=["g2", "g1"])
    assert pl_res["counts"]["accepted"] == 1
    assert load_task(cfg, "tC").placement == {"mode": "machines", "machines": ["g1", "g2"]}
    assert load_task(cfg, "tC").queue_rank == ranks["tC"]

    # Resume restores tC to bucket at its original rank, winning over tB!
    r_res = resume_tasks(cfg, ["tC"])
    assert r_res["counts"]["accepted"] == 1
    assert load_task(cfg, "tC").is_paused is False
    assert load_task(cfg, "tC").queue_rank == ranks["tC"]
    obs2 = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs2["candidate"]["task_id"] == "tC"


def test_watermark_invalidated_continuation_resets_when_mid_prefix_unblocks(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    dep = _add_ranked_task(cfg, "upstream_dep", rank=0, workdir=tmp_path, phase="running")
    # Ranks 1..20 depend on upstream_dep; rank 21 is runnable
    for rank in range(1, 21):
        _add_ranked_task(cfg, f"wait_{rank:03d}", rank=rank, workdir=tmp_path, depends_on=["upstream_dep"])
    _add_ranked_task(cfg, "runnable_021", rank=21, workdir=tmp_path)

    # First bounded slice (budget=10) stops at wait_010 with continuation
    obs1 = observe_ranked_candidate(
        cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1, max_evaluations=10
    )
    assert obs1["reason"] == "slice_exhausted"
    cont = RankedContinuation.from_dict(obs1["continuation"])
    assert cont.after_rank == 10

    # Now upstream_dep succeeds -> activation checkpoint advances!
    dep.state["projection"] = "succeeded"
    save_task(cfg, dep)

    # Passing the old continuation (after_rank=10) MUST invalidate and reset to head, selecting wait_001!
    obs2 = observe_ranked_candidate(
        cfg,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        free_capacity=1,
        continuation=cont,
        max_evaluations=10,
    )
    assert obs2["outcome"] == "candidate"
    assert obs2["candidate"]["task_id"] == "wait_001"


# ---------------------------------------------------------------------------
# Category 2: First-Fit & scale (§6.3)
# ---------------------------------------------------------------------------


def test_first_fit_skips_oversized_width_and_group_limit_and_routes_subsets(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    _add_group(cfg, "g_capped", {"g1": ("primary", 2)})
    _add_group(cfg, "g_open", {"g1": ("primary", None), "g2": ("primary", None), "g3": ("primary", None)})

    # 30 tasks in capped group at ranks 1..30 (group already at usage=2 == limit=2)
    for i in range(1, 31):
        _add_ranked_task(
            cfg, f"capped_{i:03d}", rank=i, workdir=tmp_path, gpus=1, group_name="g_capped", placement_mode="group"
        )
    # 30 8-GPU tasks in open group at ranks 31..60
    for i in range(31, 61):
        _add_ranked_task(
            cfg, f"wide8g_{i:03d}", rank=i, workdir=tmp_path, gpus=8, group_name="g_open", placement_mode="group"
        )
    # Heterogeneous subsets: [g3, g4] (not g1) at rank 61, standalone [g1, g2] at rank 62
    _add_ranked_task(
        cfg,
        "sub_4090",
        rank=61,
        workdir=tmp_path,
        gpus=1,
        group_name="g_open",
        placement_mode="machines",
        placement_machines=["g3", "g4"],
    )
    _add_ranked_task(
        cfg,
        "standalone_h100",
        rank=62,
        workdir=tmp_path,
        gpus=1,
        group_name=None,
        placement_mode="machines",
        placement_machines=["g1", "g2"],
    )

    # On 2-GPU free host with g_capped at usage=2: skips g_capped in O(1) at header,
    # skips 8-GPU bucket by width, skips [g3, g4] subset, selects standalone_h100!
    obs = observe_ranked_candidate(
        cfg,
        machine_name="g1",
        lane="gpu",
        admission_role="primary",
        free_capacity=2,
        group_gpu_usage={"g_capped": 2},
        max_evaluations=5,
    )
    assert obs["outcome"] == "candidate"
    assert obs["candidate"]["task_id"] == "standalone_h100"

    # Verify standalone subsets.json is populated and GC'd when bucket drains
    assert read_owner_subsets(cfg.shared_root, "standalone")["entries"]
    t = load_task(cfg, "standalone_h100")
    t.state["projection"] = "cancelled"
    apply_task_ready_v3_update(cfg, previous_task=load_task(cfg, "standalone_h100"), current_task=t)
    assert read_owner_subsets(cfg.shared_root, "standalone")["entries"] == {}


def test_chained_page_compaction_cleans_stale_entries(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    bkey = None
    stale_pairs = []
    for i in range(1, 22):
        t = _add_ranked_task(cfg, f"stale_{i:03d}", rank=i, workdir=tmp_path)
        bkey = bucket_address_for_task(t).bucket_key
        stale_pairs.append((t.task_id, t.ready_generation))
    assert bkey is not None
    removed = compact_bucket_stale_entries(cfg, bkey, stale_pairs)
    assert removed == 21
    assert list_matching_buckets(cfg, machine_name="g1", lane="gpu") == []


# ---------------------------------------------------------------------------
# Category 3: Primary/Borrow (Invariant 2), Gather 3-layer & Quiescence (§6.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "eligible,primary,cwd,width,visible,free,limit,used,gather,outcome,reason",
    [
        (False, True, None, 1, 2, 2, None, 0, False, "skip", "placement_rejected"),
        (True, False, None, 1, 2, 2, None, 0, False, "skip", None),
        (True, True, "missing", 1, 2, 2, None, 0, False, "skip", "working_directory:missing"),
        (True, True, None, 2, 2, 2, 2, 1, False, "skip", "group_gpu_limit_reached"),
        (True, True, None, 3, 2, 2, None, 0, False, "skip", "exceeds_machine_capacity"),
        (True, True, None, 1, 2, 2, None, 0, False, "runnable_now", None),
        (True, True, None, 1, 2, 2, 2, 1, False, "runnable_now", None),
        (True, True, None, 2, 2, 1, None, 0, False, "skip", "needs_aggregation"),
        (True, True, None, 4, 8, 2, None, 0, False, "skip", "needs_aggregation"),
        (True, True, None, 2, 2, 1, None, 0, True, "waiting_for_aggregation", "active_gather_target"),
    ],
)
def test_ranked_primary_candidate(eligible, primary, cwd, width, visible, free, limit, used, gather, outcome, reason):
    assert _evaluate_primary_candidate_pure(
        is_eligible=eligible,
        has_primary_group_worker=primary,
        working_directory_reason=cwd,
        requested_gpus=width,
        visible_gpu_count=visible,
        free_gpu_count=free,
        group_gpu_limit=limit,
        group_gpu_usage=used,
        is_active_gather_target=gather,
    ) == (outcome, reason)


def test_invariant2_primary_demand_and_slice_persisted_min_aggregation_gpu_and_cpu(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    # Un-gathered 4-GPU primary Task and 8-CPU primary Task
    _add_ranked_task(cfg, "wide_gpu_4", rank=1, workdir=tmp_path, gpus=4)
    _add_ranked_task(cfg, "wide_cpu_8", rank=2, workdir=tmp_path, cpus=8)

    # GPU lane probe on 2 free / 8 visible GPUs -> no_primary_demand with min_aggregation_needed=4
    gpu_probe = probe_ranked_primary_demand(cfg, machine_name="g1", lane="gpu", visible_capacity=8, free_capacity=2)
    assert gpu_probe["demand"] == "no_primary_demand"
    assert gpu_probe["emptiness_witness"]["min_aggregation_needed"] == 4
    assert verify_ranked_primary_emptiness(cfg, gpu_probe["emptiness_witness"]) is True

    # Proof invalidates as soon as free_capacity reaches 4!
    proof = PrimaryEmptinessProof(
        lane="gpu",
        activation_epoch=gpu_probe["emptiness_witness"]["activation_epoch"],
        activation_sequence=gpu_probe["emptiness_witness"]["activation_sequence"],
        min_aggregation_needed=gpu_probe["emptiness_witness"]["min_aggregation_needed"],
        min_exceeded_visible_needed=None,
        limit_blocked_group_usage=(),
    )
    now = datetime.now(timezone.utc)
    assert proof.is_locally_valid(visible_capacity=8, free_capacity=2, group_gpu_usage={}, now_utc=now) is True
    assert proof.is_locally_valid(visible_capacity=8, free_capacity=4, group_gpu_usage={}, now_utc=now) is False

    # CPU lane probe on 4 free / 16 visible CPUs -> no_primary_demand with min_aggregation_needed=8
    cpu_probe = probe_ranked_primary_demand(cfg, machine_name="g1", lane="cpu", visible_capacity=16, free_capacity=4)
    assert cpu_probe["demand"] == "no_primary_demand"
    assert cpu_probe["emptiness_witness"]["min_aggregation_needed"] == 8

    # Transport round-trip preserves min_aggregation_needed across slices via probe_state
    _add_ranked_task(cfg, "wide_gpu_6", rank=2, workdir=tmp_path, gpus=6)
    partial_probe = probe_ranked_primary_demand(
        cfg, machine_name="g1", lane="gpu", visible_capacity=8, free_capacity=2, max_evaluations=1
    )
    assert partial_probe["demand"] == "unresolved"
    assert partial_probe["probe_state"]["min_aggregation_needed"] == 4
    resumed_probe = probe_ranked_primary_demand(
        cfg,
        machine_name="g1",
        lane="gpu",
        visible_capacity=8,
        free_capacity=2,
        probe_state=partial_probe["probe_state"],
        max_evaluations=5,
    )
    assert resumed_probe["demand"] == "no_primary_demand"
    assert resumed_probe["emptiness_witness"]["min_aggregation_needed"] == 4


def test_gather_non_target_enforcement_and_pending_activation_blocks_borrow(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service

    cfg = _make_ranked_project(tmp_path, machine="g1")
    initialize_empty_group_service(cfg)
    _add_group(cfg, "gA", {"g1": ("primary", None), "g2": ("primary", None)})
    # T1 has active gather targeting g1; T2 is ordinary task
    _add_ranked_task(
        cfg,
        "t_gathered",
        rank=1,
        workdir=tmp_path,
        gpus=4,
        group_name="gA",
        placement_mode="group",
        gather={"gather_id": "gth1", "target_machine": "g1", "generation": 1},
    )
    _add_ranked_task(cfg, "t_second", rank=2, workdir=tmp_path, gpus=1, group_name="gA", placement_mode="group")

    # Layer 1: g2 skips t_gathered straight to t_second (no livelock!)
    obs_g2 = observe_ranked_candidate(cfg, machine_name="g2", lane="gpu", admission_role="primary", free_capacity=4)
    assert obs_g2["candidate"]["task_id"] == "t_second"

    # Layer 2: on g1 (gather target) with 2 free GPUs, t_gathered blocks borrow as waiting_for_aggregation!
    probe_g1 = probe_ranked_primary_demand(cfg, machine_name="g1", lane="gpu", visible_capacity=8, free_capacity=2)
    assert probe_g1["demand"] == "waiting_for_aggregation"

    # Pending activation transaction forces unresolved (never signs stale borrow proof)
    pending_path = activation_pending_path(cfg.shared_root)
    pending_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace(pending_path, {"project_activation_pending": {"epoch": "e1", "sequence": 1}})
    assert capture_ready_v3_witness(cfg) is None
    probe_pending = probe_ranked_primary_demand(cfg, machine_name="g2", lane="gpu", visible_capacity=8, free_capacity=2)
    assert probe_pending["demand"] == "unresolved"
    pending_path.unlink()

    # Quiescence probe: idle_job_probe applies Invariant 2 capacity filter & excludes non-target gather
    cfg_g2 = RootConfig(
        project_root=cfg.project_root, shared_root=cfg.shared_root, runtime_root=cfg.runtime_root, machine_name="g2"
    )
    # Pause t_second so only t_gathered (target=g1) remains
    pause_tasks(cfg, ["t_second"])
    q_idle = probe_ranked_quiescence(
        cfg_g2, machine_name="g2", operation_kind="idle_job_probe", gpu_capacity=4, cpu_capacity=4
    )
    assert q_idle["state"] == "quiescent"


# ---------------------------------------------------------------------------
# Category 4: Concurrency, Crash Recovery & Historical Idempotency (§6.3)
# ---------------------------------------------------------------------------


def test_submission_dirty_marker_recovery_all_three_outcomes_and_concurrent_widths(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    _add_group(cfg, "gA", {"g1": ("primary", None)})

    # Concurrent first insertions into different widths (2-GPU and 4-GPU) of same owner
    t2 = _add_ranked_task(cfg, "w2_task", rank=1, workdir=tmp_path, gpus=2, group_name="gA", placement_mode="group")
    t4 = _add_ranked_task(cfg, "w4_task", rank=2, workdir=tmp_path, gpus=4, group_name="gA", placement_mode="group")
    manifest = read_owner_manifest(cfg.shared_root, "group.gA")
    assert "pool.gpu.2" in manifest["buckets"] and "pool.gpu.4" in manifest["buckets"]
    assert manifest["revision"] >= 2

    # 1) Submission still committing -> recovery MUST retain marker
    atomic_replace(submission_path(cfg.shared_root, "sub_committing"), {"submission": {"state": "committing"}})
    write_dirty_marker(
        cfg,
        task_ids=[t2.task_id],
        old_bucket_keys=[],
        new_bucket_keys=[bucket_address_for_task(t2).bucket_key],
        expected_ready_gen={t2.task_id: 1},
        submission_op_id="sub_committing",
    )
    assert recover_dirty_markers(cfg) == 0
    assert has_dirty_markers(cfg) is True

    # 2) Transition submission to committed -> recovery reconciles, bumps index_revision, deletes marker
    rev_before = read_ready_v3_state(cfg)["index_revision"]
    atomic_replace(submission_path(cfg.shared_root, "sub_committing"), {"submission": {"state": "committed"}})
    assert recover_dirty_markers(cfg) == 1
    assert has_dirty_markers(cfg) is False
    assert read_ready_v3_state(cfg)["index_revision"] > rev_before

    # 3) Aborted submission -> recovery purges staged entry, bumps index_revision, retires marker
    atomic_replace(submission_path(cfg.shared_root, "sub_aborted"), {"submission": {"state": "aborted"}})
    bkey4 = bucket_address_for_task(t4).bucket_key
    write_dirty_marker(
        cfg,
        task_ids=[t4.task_id],
        old_bucket_keys=[],
        new_bucket_keys=[bkey4],
        expected_ready_gen={t4.task_id: 1},
        submission_op_id="sub_aborted",
    )
    rev_before_abort = read_ready_v3_state(cfg)["index_revision"]
    assert recover_dirty_markers(cfg) == 1
    assert has_dirty_markers(cfg) is False
    assert read_ready_v3_state(cfg)["index_revision"] > rev_before_abort
    assert "pool.gpu.4" not in read_owner_manifest(cfg.shared_root, "group.gA")["buckets"]


def test_historical_idempotency_digest_omitted_default_compatibility(tmp_path: Path) -> None:
    spec = [{"command": ["echo", "hi"], "working_directory": str(tmp_path), "requested_gpus": 1}]
    req_default = normalize_submission_request(spec, group_name=None, kind="single", worker_set=None)
    req_back = normalize_submission_request(
        spec, group_name=None, kind="single", worker_set=None, position_intent="back"
    )
    req_front = normalize_submission_request(
        spec, group_name=None, kind="single", worker_set=None, position_intent="front"
    )
    assert "position_intent" not in req_default.raw_request
    assert req_default.raw_request_digest == req_back.raw_request_digest
    assert req_front.raw_request["position_intent"] == "front"
    assert req_front.raw_request_digest != req_default.raw_request_digest


def test_recoverable_dependency_blocked_never_retired_and_group_change_invalidates_witness(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    _add_group(cfg, "gA", {"g1": ("borrow", None)})
    # Upstream fails -> B is dependency_blocked, NOT permanently retired!
    upstream = _add_ranked_task(cfg, "up_fail", rank=1, workdir=tmp_path, phase="failed")
    _add_ranked_task(
        cfg, "down_b", rank=2, workdir=tmp_path, group_name="gA", placement_mode="group", depends_on=["up_fail"]
    )

    # While g1 is borrow, primary probe sees no primary demand and issues witness
    probe1 = probe_ranked_primary_demand(cfg, machine_name="g1", lane="gpu", visible_capacity=4, free_capacity=4)
    assert probe1["demand"] == "no_primary_demand"
    witness = probe1["emptiness_witness"]
    assert verify_ranked_primary_emptiness(cfg, witness) is True

    # Promote g1 to primary via Group metadata change (zero ready_v3 bucket rewrites!)
    manifest_rev_before = read_owner_manifest(cfg.shared_root, "group.gA")["revision"]
    from qqtools.plugins.qexp.commands.group import change_worker

    change_worker(cfg, "gA", "g1", action="set", role="primary")
    assert read_owner_manifest(cfg.shared_root, "group.gA")["revision"] == manifest_rev_before
    # Group digest changed -> cached emptiness witness immediately invalidates!
    assert verify_ranked_primary_emptiness(cfg, witness) is False

    # Observe skips down_b while upstream is failed, but keeps down_b in bucket
    obs_blocked = observe_ranked_candidate(
        cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1
    )
    assert obs_blocked["outcome"] == "none"

    # Upstream recovers and succeeds -> down_b is still in bucket and wins First-Fit!
    upstream.state["projection"] = "succeeded"
    save_task(cfg, upstream)
    obs_ready = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs_ready["outcome"] == "candidate"
    assert obs_ready["candidate"]["task_id"] == "down_b"


def test_multipage_disk_size_bound_and_auto_compaction_preserves_exhausted(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    from qqtools.plugins.qexp.runtime.ready_v3 import BucketAddress, ready_v3_bucket_page_path

    addr = BucketAddress(owner_key="machine.g1", eligibility_key="pin.g1", lane="gpu", width=1)
    mutations = [
        BucketMutation(
            task_id=f"bulk_task_{i:04d}_padding_for_byte_budget",
            old_bucket_key=None,
            new_bucket=addr,
            new_entry=BucketEntry(queue_rank=i, task_id=f"bulk_task_{i:04d}_padding_for_byte_budget", ready_gen=1),
        )
        for i in range(1, 530)
    ]
    apply_batch_ready_v3_mutations(cfg, mutations)
    manifest = read_owner_manifest(cfg.shared_root, "machine.g1")
    meta = manifest["buckets"]["pin.g1.gpu.1"]
    assert meta["page_count"] >= 2
    for p_idx in range(meta["page_count"]):
        p_path = ready_v3_bucket_page_path(
            cfg.shared_root, "machine.g1", "pin.g1.gpu.1", p_idx, revision=meta["revision"]
        )
        assert p_path.stat().st_size < 65536

    # Auto-compaction of >16 stale entries during exhausted scan still returns exhausted (not unresolved)
    cfg2 = _make_ranked_project(tmp_path / "c2", machine="g1")
    stale_muts = [
        BucketMutation(
            task_id=f"ghost_{i:03d}",
            old_bucket_key=None,
            new_bucket=addr,
            new_entry=BucketEntry(queue_rank=i, task_id=f"ghost_{i:03d}", ready_gen=1),
        )
        for i in range(1, 22)
    ]
    apply_batch_ready_v3_mutations(cfg2, stale_muts)
    obs = observe_ranked_candidate(
        cfg2, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1, compact_stale=True
    )
    assert obs["outcome"] == "none"
    assert obs["reason"] == "no_candidate"
    assert list_matching_buckets(cfg2, machine_name="g1", lane="gpu") == []


def test_multislice_primary_probe_persists_min_aggregation_and_subset_cap_precheck(tmp_path: Path) -> None:
    cfg = _make_ranked_project(tmp_path, machine="g1")
    for idx, width in enumerate([6, 4, 5, 8], start=1):
        _add_ranked_task(cfg, f"wide_{idx}", rank=idx, workdir=tmp_path, gpus=width)

    # Scan across multiple slices with max_evaluations=2
    ps = None
    final_res = None
    for _ in range(5):
        res = probe_ranked_primary_demand(
            cfg,
            machine_name="g1",
            lane="gpu",
            visible_capacity=8,
            free_capacity=2,
            probe_state=ps,
            max_evaluations=2,
        )
        if res["demand"] == "no_primary_demand":
            final_res = res
            break
        assert res["demand"] == "unresolved"
        ps = res["probe_state"]
        assert ps is not None
    assert final_res is not None
    assert final_res["emptiness_witness"]["min_aggregation_needed"] == 4

    # Subset cap pre-check rejects 65th subset BEFORE mutating Task truth or leaving dirty markers
    from qqtools.plugins.qexp.runtime.paths import machine_path
    from qqtools.plugins.qexp.runtime.ready_v3 import MAX_SUBSETS_PER_OWNER, ready_v3_owner_subsets_path

    for m in ("z1", "z2"):
        atomic_replace(
            machine_path(cfg.shared_root, m),
            {
                "machine": {
                    "machine_name": m,
                    "project_id": "0123456789abcdef",
                    "shared_root": str(cfg.shared_root),
                    "agent_runtime": "machine",
                    "visible_gpu_ids": [0],
                }
            },
        )
    fake_subsets = {f"sub{i:03d}": [f"m{i}a", f"m{i}b"] for i in range(MAX_SUBSETS_PER_OWNER)}
    atomic_replace(
        ready_v3_owner_subsets_path(cfg.shared_root, "standalone"),
        {"subsets": {"schema_version": 1, "revision": 1, "entries": fake_subsets}},
    )
    t_cap = _add_ranked_task(cfg, "cap_task", rank=10, workdir=tmp_path, gpus=1)
    res_cap = set_task_placement(cfg, [t_cap.task_id], mode="machines", machines=["z1", "z2"])
    assert res_cap["counts"]["failed"] == 1
    assert res_cap["failed"][0]["reason"] == "subset_cap_exceeded"
    assert load_task(cfg, t_cap.task_id).placement == {"mode": "machines", "machines": ["g1"]}
    assert has_dirty_markers(cfg) is False


def test_concurrent_width_insertions_and_readonly_task_views(tmp_path: Path) -> None:
    import concurrent.futures

    cfg = _make_ranked_project(tmp_path, machine="g1")
    _add_group(cfg, "gConc", {"g1": ("primary", None)})

    def _insert_width(w: int) -> None:
        _add_ranked_task(
            cfg, f"conc_w{w}", rank=w, workdir=tmp_path, gpus=w, group_name="gConc", placement_mode="group"
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_insert_width, w) for w in (1, 2, 4, 8)]
        for f in futs:
            f.result()

    manifest = read_owner_manifest(cfg.shared_root, "group.gConc")
    for w in (1, 2, 4, 8):
        assert f"pool.gpu.{w}" in manifest["buckets"]

    # Read-only task view, task show validator/renderer, and task scheduling readiness on ranked task
    from qqtools.plugins.qexp.cli.output.task import _render_task_show, _validate_task_show
    from qqtools.plugins.qexp.runtime.observation.projection import build_task_view
    from qqtools.plugins.qexp.task_scheduling_readiness import TaskSchedulingObserver

    t1 = load_task(cfg, "conc_w1")
    view = build_task_view(t1)
    assert view["placement"] == {"mode": "group", "machines": []}
    assert view["queue_rank"] == 1
    assert view["paused"] is False
    show_payload = {
        "task": t1.to_dict()["task"],
        "dependency_gate": {"state": "ready", "reasons": []},
        "progress": {},
        "attempts": [],
        "submission": {},
    }
    _validate_task_show(show_payload)
    rendered = _render_task_show(show_payload, {"color": False})
    assert "conc_w1" in rendered

    pause_tasks(cfg, ["conc_w1"])
    obs_ready = TaskSchedulingObserver(cfg).inspect(load_task(cfg, "conc_w1"), is_committed=True)
    assert obs_ready is not None
    assert obs_ready["reason"] == "task_paused"


def test_unsupported_required_capability_diagnostic_preserves_schema_and_upgrade_context() -> None:
    schema = {
        "name": "qexp-runtime",
        "version": PROJECT_FORMAT_VERSION,
        "minimum_reader_version": PROJECT_FORMAT_VERSION,
        "created_at": utc_now(),
        "required_capabilities": ["future-capability-v2"],
    }

    with pytest.raises(UnsupportedFormatError) as exc_info:
        validate_project_schema(schema)

    exc = exc_info.value
    message = str(exc)
    assert exc.detected == schema
    assert f"expected schema {PROJECT_FORMAT_VERSION}" in message
    assert "future-capability-v2" in message
    assert repr(sorted(SUPPORTED_REQUIRED_CAPABILITIES)) in message
    assert "Upgrade qqtools on this machine before accessing this Project." in message
    assert "1.3.35" not in message
    assert "offline migration" not in message


@pytest.mark.parametrize("lane", ["gpu", "cpu"])
@pytest.mark.parametrize("case", ["ready", "stale", "missing", "unreadable", "uncommitted", "waiting", "cleanup_error"])
def test_ranked_entry_verdicts_across_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane: str, case: str
) -> None:
    from qqtools.plugins.qexp.queue_providers.ranked_v1 import provider

    cfg = _make_ranked_project(tmp_path)
    parent = _add_ranked_task(
        cfg, "parent", rank=1, workdir=tmp_path, phase="running" if case == "waiting" else "succeeded"
    )
    child = _add_ranked_task(
        cfg, "child", rank=2, workdir=tmp_path, cpus=1 if lane == "cpu" else None, depends_on=[parent.task_id]
    )
    if case == "uncommitted":
        submission_path(cfg.shared_root, child.submission_operation_id).unlink()
    reads = []
    verdicts = []
    cleanup = []

    def read(config, task_id):
        reads.append(task_id)
        if case == "missing":
            raise FileNotFoundError
        if case == "unreadable":
            raise OSError
        task = load_task(config, task_id)
        if case == "stale":
            task.ready_generation += 1
        return task

    def check_cleanup(config, kind, task_id):
        cleanup.append(task_id)
        if case == "cleanup_error":
            raise OSError("cleanup unavailable")
        return False

    monkeypatch.setattr(provider, "operation_exists", check_cleanup)

    def scan(config, *, evaluator, **kwargs):
        def trace(bucket, entry):
            verdict = evaluator(bucket, entry)
            verdicts.append((entry.task_id, verdict))
            return verdict

        result = provider.bounded_first_fit_scan(config, evaluator=trace, **kwargs)
        if kwargs["lane"] == lane:
            assert result["status"] == {"select": "selected", "stop_unresolved": "unresolved"}.get(
                verdicts[-1][1], "exhausted"
            )
            assert result["continuation"] is None
            assert (result["witness"] is None) == (result["status"] == "unresolved")
        return result

    for role, probe, options in (
        (
            "selection",
            provider.observe_ranked_candidate_raw,
            dict(lane=lane, admission_role="primary", free_capacity=1),
        ),
        ("primary", provider.probe_ranked_primary_demand_raw, dict(lane=lane, visible_capacity=1, free_capacity=1)),
        ("readiness", provider.probe_ranked_quiescence_raw, dict(operation_kind="scheduling_readiness_publish")),
        ("idle", provider.probe_ranked_quiescence_raw, dict(operation_kind="idle_job_probe")),
    ):
        reads.clear()
        verdicts.clear()
        cleanup.clear()
        options.update(machine_name="g1", scan_fn=scan, load_task_fn=read, operation_exists_fn=check_cleanup)
        if case == "cleanup_error":
            with pytest.raises(OSError, match="cleanup unavailable"):
                probe(cfg, **options)
            continue
        result = probe(cfg, **options)
        expected = {
            "ready": "select",
            "stale": "stale",
            "missing": "stale",
            "unreadable": "stop_unresolved",
            "uncommitted": "skip" if role == "selection" else "stop_unresolved",
            "waiting": "stop_unresolved" if role == "readiness" else "skip",
        }[case]
        assert verdicts == [("child", expected)]
        assert reads == (["child", "parent"] if case in {"ready", "waiting"} else ["child"])
        assert cleanup == ([] if case in {"stale", "missing", "unreadable"} else reads)
        if role in {"readiness", "idle"}:
            assert result["state"] == {"select": "active", "stop_unresolved": "pending"}.get(expected, "quiescent")


@pytest.mark.parametrize("yield_before_gate", [False, True])
def test_dependency_resume_after_cleanup_budget_boundary(tmp_path: Path, yield_before_gate: bool) -> None:
    from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import observe_ranked_candidate_raw
    from qqtools.plugins.qexp.runtime.work_budget import SliceBudget

    cfg = _make_ranked_project(tmp_path)
    deps = ["dep1", "dep2", "dep3"]
    for rank, task_id in enumerate(deps, 1):
        _add_ranked_task(cfg, task_id, rank=rank, workdir=tmp_path, phase="succeeded")
    _add_ranked_task(cfg, "child", rank=4, workdir=tmp_path, depends_on=deps)
    reads = []
    probes = []

    def observe(stop_after, cursor=None):
        now = 0

        def read(config, task_id):
            nonlocal now
            reads.append(task_id)
            if task_id == stop_after:
                now = 10**12
            return load_task(config, task_id)

        def cleanup(config, kind, task_id):
            probes.append(task_id)
            return False

        return observe_ranked_candidate_raw(
            cfg,
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            free_capacity=1,
            budget=SliceBudget(clock_ns=lambda: now),
            load_task_fn=read,
            operation_exists_fn=cleanup,
            continuation=cursor,
        )

    first = observe("dep3")
    assert reads == ["child", *deps]
    assert probes == deps[:2]
    cursor = RankedContinuation.from_dict(first["continuation"])
    assert (cursor.dependency_task_id, cursor.dependency_after_index) == ("child", 2)
    if yield_before_gate:
        # A cold submission lookup can yield before consuming the resume position.
        cursor = RankedContinuation.from_dict(observe("child", cursor)["continuation"])
        assert (cursor.dependency_task_id, cursor.dependency_after_index) == ("child", 0)
    reads.clear()
    probes.clear()
    assert observe(None, cursor)["candidate"]["task_id"] == "child"
    remaining = deps if yield_before_gate else deps[2:]
    assert reads == ["child", *remaining]
    assert probes == remaining


@pytest.mark.parametrize("fault", ["waiting", "missing", "wrong_id", "inline_cleanup", "cleanup_error"])
def test_completed_dependency_edges_are_shared_across_lanes(tmp_path: Path, fault: str) -> None:
    from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import probe_ranked_quiescence_raw

    cfg = _make_ranked_project(tmp_path)
    _add_ranked_task(cfg, "parent", rank=1, workdir=tmp_path, phase="running" if fault == "waiting" else "succeeded")
    for rank, cpus in enumerate((None, 1), 2):
        _add_ranked_task(cfg, f"child{rank}", rank=rank, workdir=tmp_path, cpus=cpus, depends_on=["parent"])
    reads = []
    probes = []

    def read(config, task_id):
        reads.append(task_id)
        if task_id == "parent":
            if fault == "missing":
                raise FileNotFoundError
            if fault == "wrong_id":
                return load_task(config, "child2")
        task = load_task(config, task_id)
        if task_id == "parent" and fault == "inline_cleanup":
            task.control["cleanup_operation_id"] = "pending"
        return task

    def cleanup(config, kind, task_id):
        probes.append(task_id)
        if fault == "cleanup_error":
            raise OSError
        return False

    result = probe_ranked_quiescence_raw(
        cfg, machine_name="g1", operation_kind="idle_job_probe", load_task_fn=read, operation_exists_fn=cleanup
    )
    if fault == "cleanup_error":
        assert result["state"] == "pending"
        assert reads == ["child2", "parent"]
    else:
        assert result["state"] == "quiescent"
        assert reads == ["child2", "parent", "child3"]
    assert probes == (["parent"] if fault in {"waiting", "cleanup_error"} else [])
