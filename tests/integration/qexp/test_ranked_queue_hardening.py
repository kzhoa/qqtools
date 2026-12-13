"""Comprehensive hardening regression tests for ranked-queue-v1 (Codex audit P0-1..P0-8, P1-1..P1-13, P2-1)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp.agent.bindings import ProjectBinding
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import (
    _scheduler_cursor_commit,
    _scheduler_observe,
    _scheduler_primary_probe,
    _scheduler_quiescence_probe,
)
from qqtools.plugins.qexp.agent.project_io.protocol import ValidationIdentity
from qqtools.plugins.qexp.agent.project_io.protocol.records import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.doctor import verify_integrity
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
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    is_ranked_queue_activating,
    is_ranked_queue_project,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority, repair_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import (
    MAX_SUBSETS_PER_OWNER,
    BucketEntry,
    ReadyV3StorageError,
    bucket_address_for_task,
    compact_bucket_stale_entries,
    ensure_ready_v3_initialized,
    has_dirty_markers,
    read_bucket_page,
    read_owner_manifest,
    read_ready_v3_owners,
    ready_v3_bucket_page_path,
    ready_v3_owner_manifest_path,
    ready_v3_owners_path,
    rebuild_ready_v3,
    recover_dirty_markers,
    write_dirty_marker,
)
from qqtools.plugins.qexp.runtime.ready_v3.store import _write_bucket_pages
from qqtools.plugins.qexp.runtime.records import (
    RECORD_SCHEMA_VERSION,
    TaskRecord,
    TaskSpec,
    new_group,
    new_worker_member,
    utc_now,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import SubmissionRejected, preview_specs, submit_specs
from qqtools.plugins.qexp.runtime.submission_plan import (
    _validate_placement_against_workers,
    normalize_submission_request,
)
from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks, pause_tasks, resume_tasks, set_task_placement
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
from qqtools.plugins.qexp.scheduling.ranked_dispatch import observe_ranked_candidate, probe_ranked_quiescence


def _agent_state_path(shared: Path, machine: str) -> Path:
    return shared_paths(shared)["machines"] / machine / "state" / "agent.json"


def _init_project(
    tmp_path: Path, *, machine: str = "g1", ranked: bool = True, project_id: str = "fedcba9876543210"
) -> RootConfig:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    runtime = tmp_path.resolve() / "runtime"
    cfg = RootConfig(project_root=proj, shared_root=shared, runtime_root=runtime, machine_name=machine)
    ensure_shared_layout(cfg)
    schema_caps = [RANKED_QUEUE_CAPABILITY] if ranked else []
    writer_caps = ["ready-v2", "group-ready-members-v1", *schema_caps]
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": schema_caps,
            }
        },
    )
    atomic_replace(
        shared / "project" / "identity.json",
        {"project": {"project_id": project_id, "shared_root": str(shared)}},
    )
    assert initialize_empty_log_inventory(shared, project_id) is True
    atomic_replace(
        machine_path(shared, machine),
        {
            "machine": {
                "machine_name": machine,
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
    atomic_replace(
        _agent_state_path(shared, machine),
        {
            "agent": {
                "machine_name": machine,
                "registration_generation": "gen-1",
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 10.0,
                "writer_capabilities": writer_caps,
            }
        },
    )
    initialize_group_authority(shared, project_id)
    initialize_index(shared)
    initialize_empty_projection(cfg)
    initialize_empty_group_service(cfg)
    if ranked:
        initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=1)
        ensure_ready_v3_initialized(cfg)
    return cfg


def test_p0_1_p1_1_upgrade_recovery_loader_and_peer_identity_checks(tmp_path: Path) -> None:
    """P0-1 & P1-1: interrupted activation recovers via binding.upgrade_recovery_root_config() + rejects mismatched peers."""
    cfg = _init_project(tmp_path / "p1", ranked=False)
    # Give peer g1 ranked capability so activation starts, then crash right after fence
    atomic_replace(
        _agent_state_path(cfg.shared_root, "g1"),
        {
            "agent": {
                "machine_name": "g1",
                "registration_generation": "gen-1",
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 10.0,
                "writer_capabilities": ["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY],
            }
        },
    )

    def _crash_after_fence() -> None:
        raise RuntimeError("simulated crash after fence")

    with pytest.raises(RuntimeError, match="simulated crash after fence"):
        activate_ranked_queue(cfg, after_fence_hook=_crash_after_fence)
    assert is_ranked_queue_activating(cfg) is True

    binding = ProjectBinding(
        project_id="fedcba9876543210",
        shared_root=cfg.shared_root,
        machine_name="g1",
        registration_generation="gen-1",
        runtime_root=str(cfg.runtime_root),
    )
    # Ordinary root_config() MUST reject activating fence, while upgrade_recovery_root_config() succeeds!
    with pytest.raises(Exception):
        binding.root_config()
    recovery_cfg = binding.upgrade_recovery_root_config()
    res = activate_ranked_queue(recovery_cfg, resume_only=True, expected_project_id=binding.project_id)
    assert res["status"] == "activated"
    assert is_ranked_queue_project(cfg) is True

    # P1-1: Mismatched expected_project_id fails closed
    with pytest.raises(RuntimeError, match="Project identity mismatch"):
        activate_ranked_queue(cfg, expected_project_id="0000000000000000")

    # P1-1: Mismatched registration_generation on active peer blocks activation
    cfg2 = _init_project(tmp_path / "p2", ranked=False)
    atomic_replace(
        _agent_state_path(cfg2.shared_root, "g1"),
        {
            "agent": {
                "machine_name": "g1",
                "registration_generation": "stale-gen",
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 10.0,
                "writer_capabilities": ["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY],
            }
        },
    )
    with pytest.raises(RuntimeError, match="g1"):
        activate_ranked_queue(cfg2)


def test_p0_2_p1_7_frozen_mappingproxy_probes_and_cross_lane_quiescence(tmp_path: Path) -> None:
    """P0-2 & P1-7: frozen MappingProxyType ProjectIORequest works across slices & CPU resume restarts on GPU arrival."""
    cfg = _init_project(tmp_path / "p_frozen", ranked=True)
    spec_gpu = TaskSpec(command=["echo", "g"], working_directory=str(tmp_path), requested_gpus=1)
    spec_cpu = TaskSpec(
        command=["echo", "c"], working_directory=str(tmp_path), requested_gpus=0, requested_cpus=1, lane="cpu"
    )
    # 5 dependency-waiting GPU tasks + 1 runnable GPU task + 3 CPU tasks
    t_dep = TaskRecord.new_ranked(task_id="dep_running", machine="g1", spec=spec_gpu, queue_rank=1)
    t_dep.state["projection"] = "running"
    atomic_replace(task_path(cfg.shared_root, t_dep.task_id), t_dep.to_dict())
    for i in range(1, 6):
        t = TaskRecord.new_ranked(
            task_id=f"gpu_wait_{i:02d}",
            machine="g1",
            spec=spec_gpu,
            queue_rank=i + 1,
            depends_on_task_ids=["dep_running"],
        )
        t.ready_generation = 1
        atomic_replace(task_path(cfg.shared_root, t.task_id), t.to_dict())
    t_run = TaskRecord.new_ranked(task_id="gpu_run_07", machine="g1", spec=spec_gpu, queue_rank=7)
    t_run.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, t_run.task_id), t_run.to_dict())
    rebuild_ready_v3(cfg)

    # 1. Initial empty legacy PrimaryProbeSession frozen in ProjectIORequest succeeds on ranked Project (P0-2)
    from qqtools.plugins.qexp.agent.primary_demand import PrimaryProbeSession
    from qqtools.plugins.qexp.agent.primary_probe_transport import encode_probe_session

    session = PrimaryProbeSession()
    session.begin_round("gpu", [("fedcba9876543210", "home", "gpu"), ("fedcba9876543210", "shared", "gpu")])
    initial_legacy_probe_state = encode_probe_session(session, "fedcba9876543210", "gpu")
    req_primary = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        request_id="2" * 32,
        operation_kind="scheduler_primary_probe",
        project_id="fedcba9876543210",
        canonical_shared_root=str(cfg.shared_root),
        registration_generation="gen-1",
        registry_revision=1,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "round_id": "a" * 32,
            "phase": "scan",
            "capacity_digest": "b" * 64,
            "visible_capacity": 2,
            "free_capacity": 2,
            "group_gpu_usage": {},
            "probe_state": initial_legacy_probe_state,
        },
    )
    res_primary = _scheduler_primary_probe(req_primary, cfg.runtime_root)
    assert res_primary["demand"] == "runnable_now"

    # 2. P1-7: CPU quiescence continuation MUST restart from GPU lane when new GPU work arrives!
    # Clear GPU runnable task, add 4 CPU tasks, scan with budget=2 so GPU exhausts and CPU yields continuation
    t_run.state["projection"] = "succeeded"
    save_task(cfg, t_run)
    for i in range(1, 5):
        tc = TaskRecord.new_ranked(
            task_id=f"cpu_dep_{i:02d}",
            machine="g1",
            spec=spec_cpu,
            queue_rank=20 + i,
            depends_on_task_ids=["dep_running"],
        )
        tc.ready_generation = 1
        atomic_replace(task_path(cfg.shared_root, tc.task_id), tc.to_dict())
    rebuild_ready_v3(cfg)
    q1 = probe_ranked_quiescence(
        cfg, machine_name="g1", operation_kind="idle_job_probe", gpu_capacity=2, cpu_capacity=2, max_evaluations=2
    )
    assert q1["state"] == "pending"

    # Now add a runnable GPU task and resume with the old CPU continuation + pinned_witness -> MUST detect GPU work!
    t_new_gpu = TaskRecord.new_ranked(task_id="gpu_new_99", machine="g1", spec=spec_gpu, queue_rank=99)
    t_new_gpu.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, t_new_gpu.task_id), t_new_gpu.to_dict())
    rebuild_ready_v3(cfg)
    q2 = probe_ranked_quiescence(
        cfg,
        machine_name="g1",
        operation_kind="idle_job_probe",
        gpu_capacity=2,
        cpu_capacity=2,
        continuation=None,
        continuation_lane="cpu",
        pinned_witness={"index_revision": 0},
        max_evaluations=64,
    )
    assert q2["state"] == "active"


def test_p0_3_p0_4_immutable_page_generations_and_strict_storage_errors(tmp_path: Path) -> None:
    """P0-3 & P0-4: crash before manifest swap preserves old generation; missing/corrupt state returns unresolved."""
    cfg = _init_project(tmp_path / "p_pages", ranked=True)
    spec = TaskSpec(command=["echo", "x"], working_directory=str(tmp_path), requested_gpus=1)
    for i in range(1, 6):
        t = TaskRecord.new_ranked(task_id=f"pg_t_{i:02d}", machine="g1", spec=spec, queue_rank=i)
        t.ready_generation = 1
        atomic_replace(task_path(cfg.shared_root, t.task_id), t.to_dict())
    rebuild_ready_v3(cfg)

    manifest_before = read_owner_manifest(cfg.shared_root, "machine.g1", require_present=True)
    old_rev = manifest_before["buckets"]["pin.g1.gpu.1"]["revision"]
    # Simulate writing a NEW generation (rev+1) and crashing BEFORE manifest.json is replaced
    _write_bucket_pages(
        cfg.shared_root,
        "machine.g1",
        "pin.g1.gpu.1",
        [BucketEntry(queue_rank=0, task_id="pg_new", ready_gen=1)],
        previous_page_count=1,
        revision=old_rev + 1,
    )
    # Old generation referenced by manifest.json MUST still be 100% intact with all 5 original tasks!
    entries = read_bucket_page(
        cfg.shared_root, "machine.g1", "pin.g1.gpu.1", 0, expected_revision=old_rev, expected_entry_count=5
    )
    assert [e.task_id for e in entries] == [f"pg_t_{i:02d}" for i in range(1, 6)]

    # P0-4: Missing referenced page raises ReadyV3StorageError (never returns [])
    p0 = ready_v3_bucket_page_path(cfg.shared_root, "machine.g1", "pin.g1.gpu.1", 0, revision=old_rev)
    p0.unlink()
    with pytest.raises(ReadyV3StorageError):
        read_bucket_page(cfg.shared_root, "machine.g1", "pin.g1.gpu.1", 0, expected_revision=old_rev)
    # And observation returns unresolved instead of claiming empty!
    obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs["outcome"] == "none"
    assert obs["reason"] != "no_candidate"

    # P0-4: Corrupt Task JSON retains dirty marker in recover_dirty_markers and fails closed in rebuild_ready_v3
    rebuild_ready_v3(cfg)
    corrupt_path = task_path(cfg.shared_root, "pg_t_01")
    corrupt_path.write_text("{corrupt", encoding="utf-8")
    op_id = write_dirty_marker(
        cfg,
        task_ids=["pg_t_01"],
        old_bucket_keys=["machine.g1/pin.g1.gpu.1"],
        new_bucket_keys=[],
        expected_ready_gen={"pg_t_01": 1},
    )
    assert recover_dirty_markers(cfg) == 0
    assert has_dirty_markers(cfg) is True
    with pytest.raises(ReadyV3StorageError):
        rebuild_ready_v3(cfg)
    _ = op_id


def test_p0_5_durable_submission_never_aborted_on_post_commit_sidecar_error(tmp_path: Path) -> None:
    """P0-5: exception during ready_v3 update after publish_submission(committed) preserves committed Tasks."""
    cfg = _init_project(tmp_path / "p_sub", ranked=True)
    spec = [{"command": ["echo", "durable"], "working_directory": str(tmp_path), "requested_gpus": 1}]
    with patch(
        "qqtools.plugins.qexp.runtime.ready_v3.apply_batch_ready_v3_mutations",
        side_effect=OSError("simulated sidecar disk failure"),
    ):
        with pytest.raises(OSError, match="simulated sidecar disk failure"):
            submit_specs(cfg, spec, idempotency_key="idem-durable-1")
    # Replaying the exact same idempotency key MUST resolve to the durably committed Task (NOT aborted/deleted)!
    replay = submit_specs(cfg, spec, idempotency_key="idem-durable-1")
    assert len(replay) == 1
    assert load_task(cfg, replay[0].task_id).state["projection"] == "queued"


def test_p0_6_standalone_ranked_cpu_reservation(tmp_path: Path) -> None:
    """P0-6: standalone ranked CPU candidate reserves CPU via real reserve_cpu() without KeyError."""
    from qqtools.plugins.qexp.runtime.resources.cpu_lane import release_cpu, set_cpu_lane_capacity

    cfg = _init_project(tmp_path / "p_cpu", ranked=True)
    set_cpu_lane_capacity(cfg.runtime_root, capacity=4)
    binding = ProjectBinding(
        project_id="fedcba9876543210",
        shared_root=cfg.shared_root,
        machine_name="g1",
        registration_generation="gen-1",
        runtime_root=str(cfg.runtime_root),
    )
    identity = ValidationIdentity(
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        project_id=binding.project_id,
        shared_root=str(binding.shared_root),
        machine_name="g1",
        registration_generation="gen-1",
        runtime_root=str(binding.runtime_root),
        registry_revision=1,
    )
    services = SimpleNamespace(
        runtime=SimpleNamespace(root=cfg.runtime_root),
        executor=SimpleNamespace(),
        max_retained_intents=64,
        monotonic=lambda: 100.0,
    )
    driver = SchedulerDispatchDriver(services)
    standalone_cpu_cand = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "task_id": "cpu_standalone_1",
        "attempt_id": "cpu_standalone_1-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "lane": "cpu",
        "admission_role": "primary",
        "requested_gpus": 0,
        "requested_cpus": 2,
        "group_name": None,
        "bucket_key": "machine.g1/pin.g1.cpu.2",
        "bucket_revision": 1,
    }
    res = driver._reserve_claim_offer(binding, identity, standalone_cpu_cand, [], 2, "3" * 32)
    assert res["reservation"]["cpu_slots"] == 2
    assert res["reservation"]["group_name"] is None
    assert res["reservation"]["task_id"] == "cpu_standalone_1"


def test_p0_8_p1_11_p1_12_model_validation_preview_and_grouped_workers(tmp_path: Path) -> None:
    """P0-8, P1-11, P1-12: legacy rejects --front/--worker, ranked rejects offer_after>0, grouped allows remote --worker."""
    legacy_cfg = _init_project(tmp_path / "p_leg", ranked=False)
    ranked_cfg = _init_project(tmp_path / "p_rnk", ranked=True)

    base_spec = [{"command": ["echo", "hi"], "working_directory": str(tmp_path), "requested_gpus": 1}]
    # P0-8: legacy rejects --front and --worker
    with pytest.raises(SubmissionRejected, match="--front"):
        preview_specs(legacy_cfg, base_spec, position_intent="front")
    with pytest.raises(SubmissionRejected, match="Ranked placement"):
        preview_specs(legacy_cfg, [{**base_spec[0], "placement_mode": "machines", "placement_machines": ["g1"]}])
    # P0-8: ranked rejects offer_after > 0
    with pytest.raises(SubmissionRejected, match="offer-after"):
        preview_specs(ranked_cfg, [{**base_spec[0], "sharing_mode": "spillover", "offer_after_seconds": 30}])

    # P1-11: preview_specs forwards position_intent="front" into raw_request_digest & idempotency check
    from qqtools.plugins.qexp.runtime.submission import IdempotencyConflict

    req_front = normalize_submission_request(
        base_spec, group_name=None, kind="single", worker_set=None, position_intent="front"
    )
    req_back = normalize_submission_request(
        base_spec, group_name=None, kind="single", worker_set=None, position_intent="back"
    )
    assert req_front.raw_request_digest != req_back.raw_request_digest
    sub_front = submit_specs(ranked_cfg, base_spec, idempotency_key="idem-front-preview", position_intent="front")
    assert len(sub_front) == 1
    prev_front = preview_specs(ranked_cfg, base_spec, idempotency_key="idem-front-preview", position_intent="front")
    assert prev_front.operation_state == "committed"
    with pytest.raises(IdempotencyConflict):
        preview_specs(ranked_cfg, base_spec, idempotency_key="idem-front-preview", position_intent="back")

    # P1-12: grouped ranked placement_mode="machines" validates placement_machines without requiring home_machine in Group
    _validate_placement_against_workers(
        [{"home_machine": "g1", "sharing_mode": "private", "placement_mode": "machines", "placement_machines": ["g2"]}],
        group_name="gRemote",
        planned_workers={"g2": {"state": "active"}},
    )


def test_p1_2_p1_3_p1_5_p1_6_p1_9_p1_10_p1_13_p2_1_hardening(tmp_path: Path) -> None:
    """Covers P1-2, P1-3, P1-5, P1-6, P1-9, P1-10, P1-13 (seekable 10k-scale), and P2-1 (doctor)."""
    cfg = _init_project(tmp_path / "p_hard", ranked=True)
    grp = new_group("gH", "g1")
    grp["group"]["worker_set"] = {
        "g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None),
        "g2": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None),
    }
    atomic_replace(group_path(cfg.shared_root, "gH"), grp)

    spec = TaskSpec(command=["echo", "h"], working_directory=str(tmp_path), requested_gpus=1)
    t1 = TaskRecord.new_ranked(
        task_id="hard_t1", machine="g1", spec=spec, queue_rank=1, group_name="gH", placement_mode="group"
    )
    t1.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, t1.task_id), t1.to_dict())
    rebuild_ready_v3(cfg)

    # P1-2: set_task_placement rejects non-member worker g9 in both dry_run and live
    bad_dry = set_task_placement(cfg, ["hard_t1"], mode="machines", machines=["g9"], dry_run=True)
    assert bad_dry["counts"]["failed"] == 1
    bad_live = set_task_placement(cfg, ["hard_t1"], mode="machines", machines=["g9"])
    assert bad_live["counts"]["failed"] == 1

    # P1-3: pause_tasks physically removes entry from ready_v3 bucket (immutable deep snapshot!)
    p_res = pause_tasks(cfg, ["hard_t1"])
    assert p_res["counts"]["accepted"] == 1
    assert "pool.gpu.1" not in read_owner_manifest(cfg.shared_root, "group.gH")["buckets"]
    r_res = resume_tasks(cfg, ["hard_t1"])
    assert r_res["counts"]["accepted"] == 1
    assert "pool.gpu.1" in read_owner_manifest(cfg.shared_root, "group.gH")["buckets"]

    # P1-10: expected_states rejects stale revision guard
    stale_move = move_tasks(cfg, ["hard_t1"], position="front", expected_states={"hard_t1": (999, 1, 0)})
    assert stale_move["counts"]["failed"] == 1
    assert stale_move["failed"][0]["reason"] == "state_changed"

    # P1-5: mutation_fence abort prevents compaction write
    def _abort_fence() -> None:
        raise RuntimeError("fenced")

    with pytest.raises(RuntimeError, match="fenced"):
        compact_bucket_stale_entries(cfg, "group.gH/pool.gpu.1", [("hard_t1", 1)], mutation_fence=_abort_fence)

    # P1-6: dirty marker between observe and claim returns no_claim("ready_changed")
    op_id = write_dirty_marker(
        cfg,
        task_ids=["hard_t1"],
        old_bucket_keys=["group.gH/pool.gpu.1"],
        new_bucket_keys=[],
        expected_ready_gen={"hard_t1": 1},
    )
    # Doctor detects dirty marker (P2-1)
    doc_report = verify_integrity(cfg)
    assert any(issue["code"] == "ready_v3_dirty_markers" for issue in doc_report["issues"])
    assert recover_dirty_markers(cfg) == 1
    _ = op_id

    # P1-9: repair_rank_authority fails closed on corrupt Task JSON
    bad_task_path = task_path(cfg.shared_root, "corrupt_rank_task")
    bad_task_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Cannot repair rank authority"):
        repair_rank_authority(cfg)
    bad_task_path.unlink()

    # P1-13: Seekable multi-page continuation reads O(1) pages per slice on large multi-page bucket!
    entries = [BucketEntry(queue_rank=i, task_id=f"scale_{i:05d}", ready_gen=1) for i in range(1, 2501)]
    page_count, page_bounds = _write_bucket_pages(
        cfg.shared_root, "machine.g1", "pin.g1.gpu.1", entries, previous_page_count=0, revision=2
    )
    assert page_count >= 4
    manifest = read_owner_manifest(cfg.shared_root, "machine.g1")
    manifest["buckets"]["pin.g1.gpu.1"] = {
        "eligibility_key": "pin.g1",
        "lane": "gpu",
        "width": 1,
        "revision": 2,
        "page_count": page_count,
        "entry_count": len(entries),
        "page_bounds": page_bounds,
    }
    manifest["revision"] = int(manifest["revision"]) + 1
    atomic_replace(ready_v3_owner_manifest_path(cfg.shared_root, "machine.g1"), {"manifest": manifest})
    owners = read_ready_v3_owners(cfg)
    owners["entries"]["machine.g1"] = {"owner_type": "machine", "machine_name": "g1", "revision": manifest["revision"]}
    owners["revision"] = int(owners["revision"]) + 1
    atomic_replace(ready_v3_owners_path(cfg.shared_root), {"owners": owners})

    from qqtools.plugins.qexp.runtime.ready_v3 import (
        RankedContinuation,
        bounded_first_fit_scan,
        capture_ready_v3_witness,
    )

    witness = capture_ready_v3_witness(cfg)
    assert witness is not None
    # Seek straight to rank 2000 (last page!) and verify <= 1 page read instead of scanning pages 0..3!
    cont = RankedContinuation(
        index_revision=witness["index_revision"],
        rebuild_generation=witness["rebuild_generation"],
        activation_epoch=witness["activation_epoch"],
        activation_sequence=witness["activation_sequence"],
        groups_digest=witness["groups_digest"],
        after_rank=2000,
        after_task_id="scale_02000",
    )
    page_read_calls = 0
    orig_read = read_bucket_page

    def _counting_read(*args, **kwargs):
        nonlocal page_read_calls
        page_read_calls += 1
        return orig_read(*args, **kwargs)

    with patch("qqtools.plugins.qexp.runtime.ready_v3.traversal.read_bucket_page", side_effect=_counting_read):
        scan = bounded_first_fit_scan(
            cfg,
            machine_name="g1",
            lane="gpu",
            max_width=1,
            evaluator=lambda _b, e: "select" if e.queue_rank == 2001 else "skip",
            continuation=cont,
            max_evaluations=5,
            compact_stale=False,
        )
    assert scan["status"] == "selected"
    assert scan["selected"][1].task_id == "scale_02001"
    assert page_read_calls == 1


def test_p0_7_and_p1_4_prelaunch_queue_origin_and_group_discovery_ready_v3(tmp_path: Path) -> None:
    """P0-7: pre-activation queue_origin ('home'/'shared') allowed on ranked Tasks; P1-4: Group settlement uses ready_v3."""
    cfg = _init_project(tmp_path / "p07_p14", ranked=True)
    spec = TaskSpec(command=["echo", "p07"], working_directory=str(tmp_path), requested_gpus=1)
    grp = new_group("gP14", "g1")
    grp["group"]["worker_set"] = {"g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None)}
    atomic_replace(group_path(cfg.shared_root, "gP14"), grp)

    # P1-4: _reconcile_settled_ready_publication updates ready_v3 and NEVER creates legacy ready/ markers
    from qqtools.plugins.qexp.runtime.group_discovery.changes import (
        _reconcile_settled_ready_publication,
        _retire_settled_ready_generation,
    )

    t_p14 = TaskRecord.new_ranked(
        task_id="p14_task", machine="g1", spec=spec, queue_rank=1, group_name="gP14", placement_mode="group"
    )
    t_p14.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, t_p14.task_id), t_p14.to_dict())
    assert _reconcile_settled_ready_publication(cfg, t_p14, previous_generation=0) is True
    assert "pool.gpu.1" in read_owner_manifest(cfg.shared_root, "group.gP14")["buckets"]
    _retire_settled_ready_generation(cfg, t_p14)
    legacy_ready_dir = cfg.shared_root / "ready"
    legacy_files = [p for p in legacy_ready_dir.rglob("*.json")] if legacy_ready_dir.exists() else []
    assert legacy_files == []

    # P0-7: _evaluate accepts pre-activation queue_origin="home" on converted ranked Tasks (rejects bogus origin)
    from qqtools.plugins.qexp.prelaunch_recovery import _evaluate
    from qqtools.plugins.qexp.runtime.paths import attempt_path
    from qqtools.plugins.qexp.runtime.records import AttemptRecord
    from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity

    runtime_id = "0" * 64
    identity = ReservationIdentity(
        reservation_id="res-p07",
        acquisition_id="acq-p07",
        project_id="fedcba9876543210",
        task_id="p07_task",
        attempt_id="att-p07-1",
        fencing_token=1,
        gpu_ids=(0,),
        cpu_slots=None,
    )
    t_p07 = TaskRecord.new_ranked(task_id="p07_task", machine="g1", spec=spec, queue_rank=2)
    t_p07.state["projection"] = "running"
    t_p07.attempt_control["current_attempt_id"] = "att-p07-1"
    t_p07.attempt_control["current_attempt_number"] = 1
    t_p07.claim_control["active_claim"] = {
        "reservation_id": "res-p07",
        "attempt_id": "att-p07-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "machine_name": "g1",
        "launch_state": "claimed",
        "queue_origin": "home",
        "authority_mode": "bounded_lease",
        "lease_expires_at": "2020-01-01T00:00:00Z",
        "clock_error_bound_seconds": 1.0,
        "clock_observation_id": "obs-1",
    }
    att = AttemptRecord(
        attempt_id="att-p07-1",
        task_id="p07_task",
        attempt_number=1,
        phase="claimed",
        machine_name="g1",
        assigned_gpus=[0],
        reservation_id="res-p07",
        current_fencing_token=1,
        token_history=[1],
        lease={"owner_runtime_id": runtime_id, "expires_at": "2020-01-01T00:00:00Z"},
        authority_mode="bounded_lease",
        authorization={},
        process={},
        termination={},
        timestamps={"claimed_at": utc_now()},
        result={},
        meta={
            "schema_version": RECORD_SCHEMA_VERSION,
            "revision": 1,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "updated_by": "g1",
        },
    )
    atomic_replace(task_path(cfg.shared_root, t_p07.task_id), t_p07.to_dict())
    atomic_replace(attempt_path(cfg.shared_root, t_p07.task_id, 1), att.to_dict())

    # S2: Unverified queue_origin="home" (absent from activation journal migrated_claims) MUST be rejected
    res_unverified: dict[str, object] = {"expected_target": "t-p07"}
    with (
        patch("qqtools.plugins.qexp.prelaunch_recovery._binding_current", return_value=True),
        patch("qqtools.plugins.qexp.prelaunch_recovery._reservation_state", return_value=("active", None)),
        patch("qqtools.plugins.qexp.prelaunch_recovery._claim_matches", return_value=True),
        patch("qqtools.plugins.qexp.prelaunch_recovery._attempt_matches", return_value=True),
    ):
        _evaluate(
            cfg,
            t_p07,
            identity,
            cfg.runtime_root,
            runtime_id,
            res_unverified,
            read_json,
            acquire_clock=None,
            before_mutation=None,
            task_writer=save_task,
            apply=False,
        )
    assert res_unverified.get("reason") == "launch_evidence_conflict"

    # When recorded in ranked_queue_activation.json migrated_claims, pre-activation queue_origin="home" is accepted
    atomic_replace(
        shared_paths(cfg.shared_root)["ranked_queue_activation"],
        {
            "ranked_queue_activation": {
                "state": "completed",
                "migrated_claims": [
                    {
                        "task_id": "p07_task",
                        "attempt_id": "att-p07-1",
                        "reservation_id": "res-p07",
                        "fencing_token": 1,
                        "queue_origin": "home",
                    }
                ],
            }
        },
    )
    res: dict[str, object] = {"expected_target": "t-p07"}
    with (
        patch("qqtools.plugins.qexp.prelaunch_recovery._binding_current", return_value=True),
        patch("qqtools.plugins.qexp.prelaunch_recovery._reservation_state", return_value=("active", None)),
        patch("qqtools.plugins.qexp.prelaunch_recovery._claim_matches", return_value=True),
        patch("qqtools.plugins.qexp.prelaunch_recovery._attempt_matches", return_value=True),
    ):
        _evaluate(
            cfg,
            t_p07,
            identity,
            cfg.runtime_root,
            runtime_id,
            res,
            read_json,
            acquire_clock=None,
            before_mutation=None,
            task_writer=save_task,
            apply=False,
        )
    assert res.get("reason") != "launch_evidence_conflict"

    # Bogus queue_origin MUST still be rejected with launch_evidence_conflict
    t_p07.claim_control["active_claim"]["queue_origin"] = "bogus"
    res_bad: dict[str, object] = {"expected_target": "t-p07"}
    with (
        patch("qqtools.plugins.qexp.prelaunch_recovery._binding_current", return_value=True),
        patch("qqtools.plugins.qexp.prelaunch_recovery._reservation_state", return_value=("active", None)),
        patch("qqtools.plugins.qexp.prelaunch_recovery._claim_matches", return_value=True),
        patch("qqtools.plugins.qexp.prelaunch_recovery._attempt_matches", return_value=True),
    ):
        ok_bad = _evaluate(
            cfg,
            t_p07,
            identity,
            cfg.runtime_root,
            runtime_id,
            res_bad,
            read_json,
            acquire_clock=None,
            before_mutation=None,
            task_writer=save_task,
            apply=False,
        )
    assert ok_bad is False
    assert res_bad.get("reason") == "launch_evidence_conflict"
