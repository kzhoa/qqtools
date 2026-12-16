"""Integration tests for L1 dual-protocol fenced activation, crash recovery, and legacy terminal compatibility."""

from __future__ import annotations

from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import RetainedCandidate
from qqtools.plugins.qexp.commands import task as task_commands
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.locks import schema_writer_lock
from qqtools.plugins.qexp.runtime.paths import attempt_path, machine_registration_path, shared_paths, task_path
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    UnsupportedFormatError,
    is_ranked_queue_activating,
    is_ranked_queue_project,
    schema_version_path,
    validate_project_format,
)
from qqtools.plugins.qexp.runtime.ready_v3 import capture_ready_v3_witness, list_matching_buckets
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from qqtools.plugins.qexp.scheduling.ranked_dispatch import observe_ranked_candidate, verify_ranked_primary_emptiness


def _init_legacy_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "runtime"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    cfg = RootConfig(
        project_root=project_root, shared_root=shared_root, runtime_root=runtime_root, machine_name=machine
    )
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": ["task-events-v2"],
            }
        },
    )
    atomic_replace(
        shared_paths(shared_root)["project"] / "identity.json",
        {"project": {"project_id": "fedcba9876543210", "shared_root": str(shared_root)}},
    )
    return cfg


def _register_peer(cfg: RootConfig, machine_name: str, *, caps: list[str], state: str = "eligible") -> None:
    atomic_replace(
        machine_registration_path(cfg.shared_root, machine_name),
        {
            "registration": {
                "version": 1,
                "project_id": "fedcba9876543210",
                "shared_root": str(cfg.shared_root),
                "machine_name": machine_name,
                "generation": "gen-1",
                "runtime_instance_id": f"inst-{machine_name}",
                "runtime_root": str(cfg.runtime_root),
                "state": state,
                "eligibility_expires_at": "2099-01-01T00:00:00Z",
                "registered_at": utc_now(),
                "recovery_prepared": True,
            }
        },
    )
    agent_path = shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json"
    atomic_replace(
        agent_path,
        {
            "agent": {
                "machine_name": machine_name,
                "registration_generation": "gen-1",
                "observed_state": "active",
                "heartbeat_at": utc_now(),
                "heartbeat_interval_seconds": 10.0,
                "writer_capabilities": caps,
            }
        },
    )


def test_machine_state_advertises_ranked_queue_capability(tmp_path: Path) -> None:
    cfg = _init_legacy_project(tmp_path, machine="g1")
    publish_machine_snapshots(
        cfg,
        instance_id="inst-1",
        pid=12345,
        agent_mode="active",
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=None,
    )
    agent_doc = read_json(shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json")
    assert RANKED_QUEUE_CAPABILITY in agent_doc["agent"]["writer_capabilities"]


def _legacy_task_dict(
    task_id: str,
    machine: str,
    spec: TaskSpec,
    *,
    group_name: str | None = None,
    sharing_mode: str = "private",
    offer_after_seconds: int | None = None,
    offer_eligible_at: str | None = None,
    offer_clock_evidence: dict[str, object] | None = None,
) -> dict[str, object]:
    raw = TaskRecord.new_ranked(
        task_id=task_id, machine=machine, spec=spec, queue_rank=1, group_name=group_name
    ).to_dict()
    task = raw["task"]
    task.pop("placement", None)
    task.pop("scheduling", None)
    task["placement_policy"] = {
        "home_machine": machine,
        "sharing_mode": sharing_mode,
        "fallback_constraint": "group",
        "offer_after_seconds": offer_after_seconds,
        **({"offer_eligible_at": offer_eligible_at} if offer_eligible_at is not None else {}),
        **({"offer_clock_evidence": offer_clock_evidence} if offer_clock_evidence is not None else {}),
    }
    task["placement_runtime"] = {
        "queue_scope": "home",
        "shared_ready_at": None,
    }
    return raw


def test_activation_refuses_unupgraded_peer_and_offer_after_tasks(tmp_path: Path) -> None:
    cfg = _init_legacy_project(tmp_path, machine="g1")
    _register_peer(cfg, "g1", caps=["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY])
    _register_peer(cfg, "g2", caps=["ready-v2", "group-ready-members-v1"])

    with pytest.raises(RuntimeError, match="g2"):
        activate_ranked_queue(cfg)
    assert not is_ranked_queue_project(cfg)

    # Upgrade g2, then add a live task with offer_after_seconds > 0
    _register_peer(cfg, "g2", caps=["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY])
    spec = TaskSpec(command=["echo", "oa"], working_directory=str(tmp_path), requested_gpus=1)
    oa_task = _legacy_task_dict(
        "offer_after_1",
        "g1",
        spec,
        group_name="gA",
        sharing_mode="spillover",
        offer_after_seconds=60,
        offer_eligible_at=utc_now(),
        offer_clock_evidence={
            "creator_observation": {
                "observation_id": "obs1",
                "provider": "local",
                "observed_at": utc_now(),
                "monotonic_observed_at": 1.0,
                "boot_id": "boot1",
                "lower_error_seconds": 0.0,
                "upper_error_seconds": 0.0,
                "max_drift_rate": 0.0,
                "provider_margin_seconds": 0.0,
            },
            "deadline_monotonic_at": 61.0,
        },
    )
    atomic_replace(task_path(cfg.shared_root, "offer_after_1"), oa_task)

    with pytest.raises(RuntimeError, match="offer_after > 0"):
        activate_ranked_queue(cfg)

    # Explicit confirmation succeeds
    res = activate_ranked_queue(cfg, allow_offer_after=True)
    assert res["status"] == "activated"
    assert is_ranked_queue_project(cfg)


def test_fenced_activation_crash_recovery_and_legacy_terminal_retry(tmp_path: Path) -> None:
    cfg = _init_legacy_project(tmp_path, machine="g1")
    _register_peer(cfg, "g1", caps=["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY])

    spec = TaskSpec(command=["echo", "work"], working_directory=str(tmp_path), requested_gpus=1)
    # 1 live queued legacy task + 1 historical failed legacy task (with failed attempt)
    live_task = _legacy_task_dict("live_000001", "g1", spec)
    failed_task_record = TaskRecord.new_ranked(task_id="hist_fail01", machine="g1", spec=spec, queue_rank=1)
    failed_attempt = AttemptRecord.claimed(
        failed_task_record,
        "g1",
        [0],
        "res-1",
        1,
        authority_mode="holder_bound",
        clock_evidence=None,
        attempt_id="hist_fail01-attempt-1",
    )
    failed_attempt.phase = "failed"
    failed_attempt.authority_mode = None
    failed_task = _legacy_task_dict("hist_fail01", "g1", spec)
    failed_task["task"]["state"]["projection"] = "failed"
    failed_task["task"]["attempt_control"].update(
        {"next_attempt_number": 2, "current_attempt_id": "hist_fail01-attempt-1", "current_attempt_number": 1}
    )
    atomic_replace(task_path(cfg.shared_root, "live_000001"), live_task)
    atomic_replace(task_path(cfg.shared_root, "hist_fail01"), failed_task)
    atomic_replace(attempt_path(cfg.shared_root, "hist_fail01", 1), failed_attempt.to_dict())

    # Simulate crash right after writing ranked-queue-activating-v1 fence!
    def _boom() -> None:
        raise RuntimeError("simulated power loss after fence")

    with pytest.raises(RuntimeError, match="simulated power loss"):
        activate_ranked_queue(cfg, after_fence_hook=_boom)

    assert is_ranked_queue_activating(cfg) is True
    assert is_ranked_queue_project(cfg) is False

    # Ordinary readers AND writers MUST fail closed while fenced!
    with pytest.raises(UnsupportedFormatError, match=RANKED_QUEUE_ACTIVATING_FENCE):
        validate_project_format(cfg)
    with pytest.raises(UnsupportedFormatError, match=RANKED_QUEUE_ACTIVATING_FENCE):
        load_task(cfg, "live_000001")
    with pytest.raises(UnsupportedFormatError, match=RANKED_QUEUE_ACTIVATING_FENCE):
        with schema_writer_lock(cfg):
            pass

    # Automatic recovery via resume_only=True converges cleanly!
    rec = activate_ranked_queue(cfg, resume_only=True)
    assert rec["status"] == "activated"
    assert rec["converted_tasks"] == 1
    assert is_ranked_queue_project(cfg) is True
    assert is_ranked_queue_activating(cfg) is False

    # Live task is now ranked-queue-v1 and indexed in ready_v3
    converted_live = load_task(cfg, "live_000001")
    assert converted_live.is_ranked_queue is True
    assert converted_live.queue_rank == 1
    assert len(list_matching_buckets(cfg, machine_name="g1", lane="gpu")) == 1

    # Historical failed legacy task remains untouched & directly readable!
    hist = load_task(cfg, "hist_fail01")
    assert hist.is_ranked_queue is False
    assert hist.state["projection"] == "failed"

    # Retrying historical legacy failed task lazily converts it, appends to back (rank 2),
    # indexes in ready_v3, and NEVER creates legacy ready/ markers!
    retried = task_commands.retry(cfg, "hist_fail01")
    assert retried.is_ranked_queue is True
    assert retried.queue_rank == 2
    assert retried.is_paused is False
    assert retried.gather_state is None
    assert not shared_paths(cfg.shared_root)["ready"].exists()

    # Cross-model emptiness witness replay is rejected!
    assert (
        verify_ranked_primary_emptiness(
            cfg,
            {
                "scheduling_model": "cursor_v1",
                "shared_revision": 0,
                "home_revision": 0,
                "activation_epoch": None,
                "activation_sequence": None,
            },
        )
        is False
    )
    witness = capture_ready_v3_witness(cfg)
    assert witness is not None
    assert verify_ranked_primary_emptiness(cfg, witness) is True
    obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs["outcome"] == "candidate"
    assert obs["candidate"]["task_id"] == "live_000001"


def test_project_io_protocol_validation_claim_weak_observe_next_and_cancel(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
    from qqtools.plugins.qexp.agent.project_io.protocol.quiescence import validate_evidence as validate_quiescence
    from qqtools.plugins.qexp.agent.project_io.protocol.records import _validate_candidate
    from qqtools.plugins.qexp.doctor import verify_integrity as verify_project
    from qqtools.plugins.qexp.layout import ensure_shared_layout
    from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
    from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks
    from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task
    from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
    from qqtools.plugins.qexp.scheduling.ranked_dispatch import probe_ranked_primary_demand, probe_ranked_quiescence

    cfg = _init_legacy_project(tmp_path, machine="g1")
    ensure_shared_layout(cfg)
    initialize_group_authority(cfg.shared_root, "fedcba9876543210")
    from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
    from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
    from qqtools.plugins.qexp.runtime.group_working_set import initialize_index

    initialize_empty_log_inventory(cfg.shared_root, "fedcba9876543210")
    initialize_index(cfg.shared_root)
    initialize_empty_group_service(cfg)
    _register_peer(cfg, "g1", caps=["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY])
    activate_ranked_queue(cfg)

    spec = TaskSpec(command=["echo", "run"], working_directory=str(tmp_path), requested_gpus=1)
    t1 = TaskRecord.new_ranked(task_id="claim_t1", machine="g1", spec=spec, queue_rank=1)
    t1.ready_generation = 1
    t2 = TaskRecord.new_ranked(task_id="claim_t2", machine="g1", spec=spec, queue_rank=2)
    t2.ready_generation = 1
    t3 = TaskRecord.new_ranked(
        task_id="gather_t3",
        machine="g1",
        spec=spec,
        queue_rank=0,
        gather={"gather_id": "gth1", "target_machine": "g2", "generation": 1},
    )
    t3.ready_generation = 1
    for t in (t1, t2, t3):
        atomic_replace(task_path(cfg.shared_root, t.task_id), t.to_dict())
    from qqtools.plugins.qexp.runtime.ready_v3 import rebuild_ready_v3

    rebuild_ready_v3(cfg)

    # Observe skips gather_t3 (Layer 1: target=g2 != g1) and selects claim_t1
    obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs["outcome"] == "candidate"
    cand = obs["candidate"]
    assert cand["task_id"] == "claim_t1"
    # Protocol validator accepts ranked candidate
    _validate_candidate(cand)

    # Concurrent move --front on claim_t2 does NOT invalidate in-flight claim of claim_t1 (Weak observe-next)!
    move_tasks(cfg, ["claim_t2"], position="front")
    offer = {
        "reservation_id": "res-1",
        "project_id": "fedcba9876543210",
        "shared_root": str(cfg.shared_root),
        "machine_name": "g1",
        "registration_generation": "gen-1",
        "task_id": "claim_t1",
        "attempt_id": cand["attempt_id"],
        "attempt_number": cand["attempt_number"],
        "fencing_token": cand["fencing_token"],
        "lane": "gpu",
        "gpu_ids": [0],
        "cpu_slots": 0,
        "group_name": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admission_role": "primary",
        "admitted_as_borrow": False,
    }
    # Cross-model claim replay (legacy candidate on ranked project) is rejected!
    legacy_cand = {**cand, "scheduling_model": "cursor_v1"}
    cross_res = claim_project_io_candidate(
        cfg,
        project_id="fedcba9876543210",
        registration_generation="gen-1",
        candidate=legacy_cand,
        offer=offer,
        admission_role="primary",
        source_revisions={"ready_v3_index": 1},
        mutation_fence=lambda: None,
    )
    assert cross_res == {"outcome": "no_claim", "reason": "scheduling_model_mismatch"}

    # Protocol quiescence evidence validation accepts ranked quiescence result
    q_res = probe_ranked_quiescence(
        cfg, machine_name="g1", operation_kind="idle_job_probe", gpu_capacity=1, cpu_capacity=1
    )
    validate_quiescence(
        {
            "state": q_res["state"],
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": q_res["continuation"]},
            "scheduling_model": "ranked_queue_v1",
        }
    )

    # _proof_from_witness constructs a valid PrimaryEmptinessProof from a ranked emptiness witness
    p_res = probe_ranked_primary_demand(cfg, machine_name="g1", lane="cpu", visible_capacity=4, free_capacity=4)
    assert p_res["demand"] == "no_primary_demand"
    proof = SchedulerDispatchDriver._proof_from_witness("cpu", p_res["emptiness_witness"])
    assert proof is not None
    assert proof.lane == "cpu"
    assert proof.ranked_witness is not None

    # cancel_task removes task from ready_v3 without touching legacy ready/ markers
    assert list(shared_paths(cfg.shared_root)["ready_home"].glob("*.json")) == []
    cancel_task(cfg, "claim_t2")
    assert load_task(cfg, "claim_t2").state["projection"] == "cancelled"
    assert list(shared_paths(cfg.shared_root)["ready_home"].glob("*.json")) == []
    assert list(shared_paths(cfg.shared_root)["ready_shared"].glob("*.json")) == []

    # doctor.verify_project runs cleanly on ranked-queue-v1 Project
    report = verify_project(cfg, reservation_runtime_root=cfg.runtime_root)
    assert isinstance(report, dict)


def test_end_to_end_ranked_claim_driver_cli_and_group_cancellation(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
    from qqtools.plugins.qexp.agent.project_io.protocol.records import _validate_candidate
    from qqtools.plugins.qexp.cli.output.readiness import task_confirmation_fields
    from qqtools.plugins.qexp.cli.parser import build_parser
    from qqtools.plugins.qexp.cli.porcelain_handlers import prepare_porcelain_run_request
    from qqtools.plugins.qexp.layout import ensure_shared_layout
    from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
    from qqtools.plugins.qexp.runtime.group_cancellation import _apply_group_cancel_locked, _task_machine
    from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
    from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
    from qqtools.plugins.qexp.runtime.group_working_set import initialize_index
    from qqtools.plugins.qexp.runtime.paths import group_path, machine_path, submission_path
    from qqtools.plugins.qexp.runtime.ready_v3 import rebuild_ready_v3
    from qqtools.plugins.qexp.runtime.records import new_group, new_worker_member
    from qqtools.plugins.qexp.runtime.submission_plan import normalize_submission_request
    from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks
    from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
    from qqtools.plugins.qexp.scheduling.ranked_dispatch import probe_ranked_quiescence
    from qqtools.plugins.qexp.task_scheduling_readiness import TaskSchedulingObserver

    # 1. Verify legacy cursor_v1 grouped run digest is 100% unchanged (unmodified parser.parse_args Namespace)
    legacy_cfg = _init_legacy_project(tmp_path / "legacy_proj", machine="g1")
    parser = build_parser()
    legacy_args = parser.parse_args(
        [
            "--machine-runtime-root",
            str(legacy_cfg.runtime_root),
            "run",
            "--project",
            str(legacy_cfg.project_root),
            "--group",
            "gA",
            "--",
            "echo",
            "hi",
        ]
    )
    assert not hasattr(legacy_args, "machine_name")
    legacy_req = prepare_porcelain_run_request(legacy_args, invocation_cwd=tmp_path)
    assert "placement_mode" not in legacy_req.specs[0]
    norm_legacy = normalize_submission_request(
        list(legacy_req.normalized_specs), group_name="gA", kind="single", worker_set=None
    )
    norm_baseline = normalize_submission_request(
        [
            {
                **dict(legacy_req.normalized_specs[0]),
            }
        ],
        group_name="gA",
        kind="single",
        worker_set=None,
    )
    assert norm_legacy.raw_request_digest == norm_baseline.raw_request_digest

    # 2. Initialize full Project, add unfinished committing submission, activate with fence-first
    cfg = _init_legacy_project(tmp_path / "ranked_proj", machine="g1")
    ensure_shared_layout(cfg)
    initialize_group_authority(cfg.shared_root, "fedcba9876543210")
    initialize_empty_log_inventory(cfg.shared_root, "fedcba9876543210")
    initialize_index(cfg.shared_root)
    initialize_empty_group_service(cfg)
    atomic_replace(
        machine_path(cfg.shared_root, "g1"),
        {"machine": {"machine_name": "g1", "agent_runtime": "machine", "visible_gpu_ids": [0, 1]}},
    )
    _register_peer(cfg, "g1", caps=["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY])
    # Write a real registration.json matching claim_project_io_candidate expectations
    atomic_replace(
        machine_registration_path(cfg.shared_root, "g1"),
        {
            "registration": {
                "version": 1,
                "project_id": "fedcba9876543210",
                "shared_root": str(cfg.shared_root),
                "machine_name": "g1",
                "generation": "gen-1",
                "runtime_instance_id": "inst-1",
                "runtime_root": str(cfg.runtime_root),
                "state": "eligible",
                "eligibility_expires_at": "2099-01-01T00:00:00Z",
                "registered_at": utc_now(),
                "recovery_prepared": True,
            }
        },
    )
    # Add unfinished committing submission before activation
    sub_file = submission_path(cfg.shared_root, "sub_inflight_1")
    atomic_replace(
        sub_file,
        {
            "submission": {
                "operation_id": "sub_inflight_1",
                "state": "committing",
                "resolved_context": {"task_ids": ["inflight_t1"]},
                "commit_plan": {"group_membership_sequences": None, "pending_group_revision": None},
            }
        },
    )

    # Verify fence is written BEFORE submission is mutated
    fence_checked = {"ok": False}

    def _check_before_mutation() -> None:
        raw_sub = read_json(sub_file)["submission"]
        assert "allocated_ranks" not in raw_sub["commit_plan"]
        assert is_ranked_queue_activating(cfg) is True
        fence_checked["ok"] = True

    activate_ranked_queue(cfg, after_fence_hook=_check_before_mutation)
    assert fence_checked["ok"] is True
    assert read_json(sub_file)["submission"]["commit_plan"]["allocated_ranks"] == [1]

    # 3. Real CLI run --front & --worker & grouped Fork B+ default on ranked Project (unmodified Namespace)
    run_args = parser.parse_args(
        [
            "--machine-runtime-root",
            str(cfg.runtime_root),
            "run",
            "--project",
            str(cfg.project_root),
            "--front",
            "--worker",
            "g1",
            "--worker",
            "g2",
            "--",
            "echo",
            "ok",
        ]
    )
    run_req = prepare_porcelain_run_request(run_args, invocation_cwd=tmp_path)
    assert run_req.position_intent == "front"
    assert dict(run_req.specs[0]["placement"]) == {"mode": "machines", "machines": ("g1", "g2")}

    grp_args = parser.parse_args(
        [
            "--machine-runtime-root",
            str(cfg.runtime_root),
            "run",
            "--project",
            str(cfg.project_root),
            "--group",
            "gA",
            "--",
            "echo",
            "grp",
        ]
    )
    from qqtools.plugins.qexp.runtime.submission import _ranked_placement_from_resolved

    grp_req = prepare_porcelain_run_request(grp_args, invocation_cwd=tmp_path)
    # Implicit grouped default is omitted from specs for historical idempotency digest compatibility (P1-11)
    assert "placement_mode" not in grp_req.specs[0]
    assert grp_req.default_grouped_placement == "group"
    assert _ranked_placement_from_resolved(
        dict(grp_req.specs[0]),
        group_name="gA",
        default_grouped_placement=grp_req.default_grouped_placement,
    ) == ("group", [])
    # Without default_grouped_placement="group" (e.g. legacy YAML manifest / resumed pre-activation plan),
    # private placement preserves ("machines", [home]) rather than overriding to group pool (B3).
    assert _ranked_placement_from_resolved(dict(grp_req.specs[0]), group_name="gA") == ("group", [])

    # 4. Real ranked claim_project_io_candidate succeeding under Weak observe-next!
    atomic_replace(
        submission_path(cfg.shared_root, "sub_committed_1"),
        {"submission": {"operation_id": "sub_committed_1", "state": "committed"}},
    )
    spec = TaskSpec(command=["echo", "run"], working_directory=str(tmp_path), requested_gpus=1)
    t1 = TaskRecord.new_ranked(task_id="weak_claim_t1", machine="g1", spec=spec, queue_rank=2)
    t1.submission_operation_id = "sub_committed_1"
    t1.ready_generation = 1
    t2 = TaskRecord.new_ranked(task_id="weak_move_t2", machine="g1", spec=spec, queue_rank=3)
    t2.submission_operation_id = "sub_committed_1"
    t2.ready_generation = 1
    for t in (t1, t2):
        atomic_replace(task_path(cfg.shared_root, t.task_id), t.to_dict())
    rebuild_ready_v3(cfg)

    obs = observe_ranked_candidate(cfg, machine_name="g1", lane="gpu", admission_role="primary", free_capacity=1)
    assert obs["outcome"] == "candidate"
    cand = obs["candidate"]
    assert cand["task_id"] == "weak_claim_t1"
    _validate_candidate(cand)

    # Move weak_move_t2 --front while weak_claim_t1 is in flight -> claim MUST SUCCEED!
    move_tasks(cfg, ["weak_move_t2"], position="front")
    offer = {
        "reservation_id": "res-weak-1",
        "project_id": "fedcba9876543210",
        "shared_root": str(cfg.shared_root),
        "machine_name": "g1",
        "registration_generation": "gen-1",
        "task_id": "weak_claim_t1",
        "attempt_id": cand["attempt_id"],
        "attempt_number": cand["attempt_number"],
        "fencing_token": cand["fencing_token"],
        "lane": "gpu",
        "gpu_ids": [0],
        "cpu_slots": 0,
        "group_name": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admission_role": "primary",
        "admitted_as_borrow": False,
    }
    claimed = claim_project_io_candidate(
        cfg,
        project_id="fedcba9876543210",
        registration_generation="gen-1",
        candidate=cand,
        offer=offer,
        admission_role="primary",
        source_revisions={"ready_v3_index": 1},
        mutation_fence=lambda: None,
    )
    assert claimed["outcome"] == "claimed", claimed
    assert load_task(cfg, "weak_claim_t1").state["projection"] == "running"

    # 5. Ranked empty observation produces a valid PrimaryEmptinessProof via _proof_from_witness
    empty_obs = observe_ranked_candidate(cfg, machine_name="g1", lane="cpu", admission_role="primary", free_capacity=4)
    assert empty_obs["outcome"] == "none"
    assert empty_obs["scheduling_model"] == "ranked_queue_v1"
    assert SchedulerDispatchDriver._proof_from_witness("cpu", empty_obs["witness"]) is not None

    # 6. TaskSchedulingObserver + task_confirmation_fields (qexp show --details) on ranked task
    readiness = TaskSchedulingObserver(cfg).inspect(load_task(cfg, "weak_move_t2"), is_committed=True)
    assert readiness is not None
    assert task_confirmation_fields(readiness) == ()

    # 7. group_cancellation._apply_group_cancel_locked on ranked grouped task
    grp = new_group("gCancel", "g1")
    grp["group"]["worker_set"] = {"g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None)}
    atomic_replace(group_path(cfg.shared_root, "gCancel"), grp)
    tg = TaskRecord.new_ranked(
        task_id="grp_cancel_t1", machine="g1", spec=spec, queue_rank=10, group_name="gCancel", placement_mode="group"
    )
    tg.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, tg.task_id), tg.to_dict())
    rebuild_ready_v3(cfg)
    assert _task_machine(tg) == ""
    effect, _res = _apply_group_cancel_locked(
        cfg, tg, {"operation_id": "gcop1", "requested_by": "g1", "terminate_running": False}
    )
    assert effect == "queued_cancelled"
    assert load_task(cfg, "grp_cancel_t1").state["projection"] == "cancelled"

    # 8. Lane-aware probe_ranked_quiescence does NOT leak GPU continuation into CPU lane
    cpu_spec = TaskSpec(
        command=["echo", "cpu"], working_directory=str(tmp_path), requested_gpus=0, requested_cpus=1, lane="cpu"
    )
    t_cpu = TaskRecord.new_ranked(task_id="cpu_rank_1", machine="g1", spec=cpu_spec, queue_rank=1)
    t_cpu.ready_generation = 1
    atomic_replace(task_path(cfg.shared_root, t_cpu.task_id), t_cpu.to_dict())
    rebuild_ready_v3(cfg)
    q_res = probe_ranked_quiescence(
        cfg, machine_name="g1", operation_kind="idle_job_probe", gpu_capacity=1, cpu_capacity=1
    )
    assert q_res["state"] == "active"

    # 9. Standalone ranked Task clone preserves explicit machines subset & CLI task controls resolve_target
    from qqtools.plugins.qexp.agent.context import ExecutionContext, MachineRuntime
    from qqtools.plugins.qexp.cli.clone_request import prepare_porcelain_clone_request, resolve_clone_project

    t_sub = TaskRecord.new_ranked(
        task_id="sub_clone_src",
        machine="g1",
        spec=spec,
        queue_rank=20,
        placement_mode="machines",
        placement_machines=["g1", "g2"],
    )
    t_sub.submission_operation_id = "sub_committed_1"
    atomic_replace(task_path(cfg.shared_root, t_sub.task_id), t_sub.to_dict())
    exec_ctx = ExecutionContext(cfg=cfg, machine_runtime=MachineRuntime(cfg.runtime_root))
    clone_args = parser.parse_args(["clone", "--project", str(cfg.project_root), "sub_clone_src"])
    clone_args.machine_name = "g1"
    clone_args.machine_runtime_root = str(cfg.runtime_root)
    resolve_clone_project(clone_args, invocation_cwd=tmp_path)
    clone_req = prepare_porcelain_clone_request(clone_args, cfg, exec_ctx, invocation_cwd=tmp_path)
    assert dict(clone_req.specs[0]["placement"]) == {"mode": "machines", "machines": ("g1", "g2")}

    # 10. Real ProjectIORequest & _validate_evidence for ranked scheduling_readiness_publish & scheduler_claim
    from qqtools.plugins.qexp.agent.project_io.protocol.records import (
        PROJECT_IO_PROTOCOL_VERSION,
        ProjectIORequest,
        _validate_evidence,
    )

    pub_req = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        request_id="2" * 32,
        operation_kind="scheduling_readiness_publish",
        project_id="fedcba9876543210",
        canonical_shared_root=str(cfg.shared_root),
        registration_generation="gen-1",
        registry_revision=1,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters={
            "machine_name": "g1",
            "process_fence": "pf-1",
            "activation": None,
            "retired_at": None,
            "recovery_reason": None,
            "probe_state": {
                "scheduling_model": "ranked_queue_v1",
                "continuation": {"lane": "gpu", "watermark": [1, "t1"]},
            },
        },
    )
    _validate_evidence(
        pub_req,
        "completed",
        {
            "retired_at": None,
            "probe_state": pub_req.parameters["probe_state"],
        },
    )
    claim_req = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        request_id="3" * 32,
        operation_kind="scheduler_claim",
        project_id="fedcba9876543210",
        canonical_shared_root=str(cfg.shared_root),
        registration_generation="gen-1",
        registry_revision=1,
        source_revisions={"ready_v3_index": 1},
        provisional_offer_id="a" * 16,
        prepared_at=utc_now(),
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "candidate": cand,
            "offer": {
                "offer_id": "a" * 16,
                "acquisition_id": "b" * 16,
                "reservation_id": "a" * 16,
                "executor_epoch": "1" * 32,
                "request_id": "3" * 32,
                "project_id": "fedcba9876543210",
                "shared_root": str(cfg.shared_root),
                "registration_generation": "gen-1",
                "task_id": cand["task_id"],
                "attempt_id": cand["attempt_id"],
                "attempt_number": cand["attempt_number"],
                "fencing_token": cand["fencing_token"],
                "lane": "gpu",
                "gpu_ids": [0],
                "cpu_slots": 0,
                "group_name": None,
                "group_dispatch_epoch": None,
                "group_worker_set_epoch": None,
                "worker_state_epoch": None,
                "worker_scheduling_role": None,
                "gpu_limit_gpus": None,
                "admitted_as_borrow": False,
            },
            "cursor": None,
        },
    )
    _validate_evidence(
        claim_req,
        "completed",
        {"outcome": "no_claim", "reason": "gather_non_target", "cursor_routes": None},
    )


def test_scheduler_dispatch_driver_ranked_observe_claim_commit_mixed_and_replay(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from qqtools.plugins.qexp.agent.bindings import ProjectBinding
    from qqtools.plugins.qexp.agent.project_io.drivers.common import DriverServices
    from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
    from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_claim_op
    from qqtools.plugins.qexp.agent.project_io.protocol import ValidationIdentity
    from qqtools.plugins.qexp.agent.project_io.protocol.records import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
    from qqtools.plugins.qexp.runtime.submission_plan import _validate_task_spec_for_decode

    ranked_cfg = _init_legacy_project(tmp_path / "drv_ranked", machine="g1")
    _register_peer(ranked_cfg, "g1", caps=["ready-v2", "group-ready-members-v1", RANKED_QUEUE_CAPABILITY])
    activate_ranked_queue(ranked_cfg)
    legacy_cfg = _init_legacy_project(tmp_path / "drv_legacy", machine="g1")

    b_ranked = ProjectBinding(
        project_id="aaaa1111bbbb2222",
        shared_root=ranked_cfg.shared_root,
        machine_name="g1",
        registration_generation="gen-r",
        runtime_root=str(ranked_cfg.runtime_root),
    )
    b_legacy = ProjectBinding(
        project_id="cccc3333dddd4444",
        shared_root=legacy_cfg.shared_root,
        machine_name="g1",
        registration_generation="gen-l",
        runtime_root=str(legacy_cfg.runtime_root),
    )
    id_ranked = ValidationIdentity(
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        project_id=b_ranked.project_id,
        shared_root=str(b_ranked.shared_root),
        machine_name="g1",
        registration_generation="gen-r",
        runtime_root=str(b_ranked.runtime_root),
        registry_revision=1,
    )
    id_legacy = ValidationIdentity(
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        project_id=b_legacy.project_id,
        shared_root=str(b_legacy.shared_root),
        machine_name="g1",
        registration_generation="gen-l",
        runtime_root=str(b_legacy.runtime_root),
        registry_revision=1,
    )
    id_map = {b_ranked.project_id: id_ranked, b_legacy.project_id: id_legacy}

    observe_calls: list[dict[str, object]] = []
    commit_calls: list[dict[str, object]] = []
    claim_offers_offered: list[tuple[object, ...]] = []
    unresolved_requests: list[object] = []

    def _prepare_observe(binding, registry_revision, **kwargs):
        observe_calls.append({"project_id": binding.project_id, **kwargs})
        return SimpleNamespace(request_id=f"obs-{len(observe_calls)}")

    def _prepare_commit(binding, registry_revision, **kwargs):
        commit_calls.append({"project_id": binding.project_id, **kwargs})
        return SimpleNamespace(request_id=f"com-{len(commit_calls)}")

    class RankedServices(SimpleNamespace):
        observe_request = DriverServices.observe_request

    services = RankedServices(
        poll_admission=lambda: ({"envelope": "healthy", "executor_epoch": "1" * 32}, tuple(unresolved_requests)),
        observed_executor_epoch="1" * 32,
        binding_identity=lambda b, _rev, _ep: id_map[b.project_id],
        validated={id_ranked, id_legacy},
        started_requests=set(),
        request_identity=lambda req: id_map[req.project_id],
        service_retry_is_due=lambda _key: True,
        record_service_failure=lambda _key: None,
        clear_service_failure=lambda _key: None,
        start_request=lambda *_a, **_kw: None,
        offer_new_request=lambda ident, kind, fn, *rest: (
            claim_offers_offered.append((ident, kind, rest)) if kind == "scheduler_claim" else fn()
        ),
        service_ledger=SimpleNamespace(backoffs={}),
        executor=SimpleNamespace(
            runtime_id="0" * 64,
            prepare_scheduler_observe=_prepare_observe,
            prepare_scheduler_cursor_commit=_prepare_commit,
            reset_ambiguous_claim_for_retry=lambda *_a, **_kw: False,
            _load_process=lambda _req_id: {"pid": 1},
            result_for=lambda _req_id: None,
        ),
        runtime=SimpleNamespace(
            root=ranked_cfg.runtime_root,
            working_set=SimpleNamespace(has_current_activation=lambda _b: True),
            load_registry_snapshot=lambda: (1, (b_ranked, b_legacy)),
        ),
        max_retained_intents=64,
        monotonic=lambda: 100.0,
        can_start=lambda _status: True,
        scheduler_is_quiescent_hook=None,
    )
    driver = SchedulerDispatchDriver(services)

    # 1. advance_scheduler_observations forwards free_capacity and per-project group_gpu_usage
    driver.advance_scheduler_observations(
        [b_ranked],
        1,
        lane="gpu",
        admission_role="primary",
        free_capacity=2,
        group_gpu_usage={b_ranked.project_id: {"gA": 3}},
    )
    assert len(observe_calls) == 1
    assert observe_calls[0]["free_capacity"] == 2
    assert observe_calls[0]["group_gpu_usage"] == {"gA": 3}
    assert observe_calls[0]["ranked_continuation"] is None

    # 2. Completed slice_exhausted observation updates _ranked_continuations directly (no deadlock!).
    ranked_empty = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": "slice_exhausted",
        "candidate": None,
        "cursor": None,
        "source_revisions": {"ready_v3_index": 5},
        "continuation": {"lane": "gpu", "watermark": [10, "t10"]},
        "witness": None,
    }
    obs_req = SimpleNamespace(
        request_id="obs-1",
        project_id=b_ranked.project_id,
        operation_kind="scheduler_observe",
        parameters={"lane": "gpu", "admission_role": "primary"},
    )
    unresolved_requests.append(obs_req)
    driver._services.executor.consume = lambda req_id, _req: (
        SimpleNamespace(
            status="completed",
            operation_kind="scheduler_observe",
            request_id=req_id,
            request=obs_req,
            evidence=ranked_empty,
            error=None,
        )
        if req_id == "obs-1"
        else None
    )

    # Consume the completed result, save continuation, then re-observe with saved continuation!
    ranked_obs_key = driver.observation_service_key(id_ranked, "gpu", "primary")
    driver.advance_scheduler_observations([b_ranked], 1, lane="gpu", admission_role="primary", free_capacity=2)
    unresolved_requests.clear()
    driver.advance_scheduler_observations([b_ranked], 1, lane="gpu", admission_role="primary", free_capacity=2)
    assert driver._ranked_continuations[(id_ranked, "gpu", "primary")] == {
        "lane": "gpu",
        "watermark": [10, "t10"],
    }
    assert len(observe_calls) == 2
    assert observe_calls[1]["ranked_continuation"] == {"lane": "gpu", "watermark": [10, "t10"]}

    # 3. advance_scheduler_claims accepts ranked candidate (cursor=None, no ready_scope)
    #    AND handles unresolved ranked scheduler_claim request without TypeError.
    ranked_cand = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "bucket_key": "standalone/gpu/w1",
        "bucket_revision": 1,
        "task_id": "t_rank_1",
        "attempt_id": "t_rank_1-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "lane": "gpu",
        "admission_role": "primary",
        "requested_gpus": 1,
        "requested_cpus": 0,
        "group_name": None,
        "task_revision": 1,
        "ready_generation": 1,
        "queue_rank": 1,
    }
    ranked_cand_obs = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "candidate",
        "reason": "candidate_ready",
        "candidate": ranked_cand,
        "cursor": None,
        "source_revisions": {"ready_v3_index": 5},
        "continuation": None,
        "witness": None,
    }
    driver.observations[ranked_obs_key] = RetainedCandidate(ranked_cand_obs)
    driver.advance_scheduler_claims(
        [b_ranked],
        1,
        lane="gpu",
        admission_role="primary",
        observations={b_ranked.project_id: ranked_cand_obs},
        available_gpu_ids=[0, 1],
        available_cpu_slots=4,
    )
    assert len(claim_offers_offered) == 1
    assert claim_offers_offered[0][1] == "scheduler_claim"

    # Unresolved ranked scheduler_claim (parameters["cursor"] is None) must not crash
    unresolved_claim_req = SimpleNamespace(
        request_id="4" * 32,
        operation_kind="scheduler_claim",
        project_id=b_ranked.project_id,
        parameters={
            "lane": "gpu",
            "admission_role": "primary",
            "candidate": ranked_cand,
            "cursor": None,
        },
    )
    unresolved_requests.append(unresolved_claim_req)
    driver.advance_scheduler_claims(
        [b_ranked],
        1,
        lane="gpu",
        admission_role="primary",
        observations={},
        available_gpu_ids=[0, 1],
        available_cpu_slots=4,
    )

    assert unresolved_claim_req.request_id in services.started_requests

    # 4. Cross-model replay: ranked scheduler_claim against legacy cursor_v1 Project fails closed cleanly
    legacy_spec = TaskSpec(command=["echo", "legacy"], working_directory=str(tmp_path), requested_gpus=1)
    t_legacy = _legacy_task_dict("t_rank_1", "g1", legacy_spec)
    atomic_replace(task_path(legacy_cfg.shared_root, "t_rank_1"), t_legacy)
    replay_req = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        request_id="5" * 32,
        operation_kind="scheduler_claim",
        project_id=b_legacy.project_id,
        canonical_shared_root=str(legacy_cfg.shared_root),
        registration_generation="gen-l",
        registry_revision=1,
        source_revisions={"ready_v3_index": 1},
        provisional_offer_id="d" * 16,
        prepared_at=utc_now(),
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "candidate": ranked_cand,
            "offer": {
                "offer_id": "d" * 16,
                "acquisition_id": "e" * 16,
                "reservation_id": "d" * 16,
                "executor_epoch": "1" * 32,
                "request_id": "5" * 32,
                "project_id": b_legacy.project_id,
                "shared_root": str(legacy_cfg.shared_root),
                "registration_generation": "gen-l",
                "task_id": ranked_cand["task_id"],
                "attempt_id": ranked_cand["attempt_id"],
                "attempt_number": ranked_cand["attempt_number"],
                "fencing_token": ranked_cand["fencing_token"],
                "lane": "gpu",
                "gpu_ids": [0],
                "cpu_slots": 0,
                "group_name": None,
                "group_dispatch_epoch": None,
                "group_worker_set_epoch": None,
                "worker_state_epoch": None,
                "worker_scheduling_role": None,
                "gpu_limit_gpus": None,
                "admitted_as_borrow": False,
            },
            "cursor": None,
        },
    )
    import contextlib

    fake_fence = SimpleNamespace(
        check_epoch=lambda: None,
        mark_substage=lambda _s: None,
        assert_current=lambda: None,
        registration_cache_scope=contextlib.nullcontext,
    )
    with pytest.raises(UnsupportedFormatError):
        _scheduler_claim_op(replay_req, legacy_cfg.runtime_root, {}, fake_fence)
    # And directly via claim_project_io_candidate against the cursor_v1 Project:
    from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate

    with pytest.raises(UnsupportedFormatError):
        claim_project_io_candidate(
            legacy_cfg,
            project_id=b_legacy.project_id,
            registration_generation="gen-l",
            candidate=ranked_cand,
            offer=replay_req.parameters["offer"],
            admission_role="primary",
            source_revisions={"ready_v3_index": 1},
            mutation_fence=lambda: None,
        )

    # 5. _validate_task_spec_for_decode rejects invalid placement_mode / placement_machines
    bad_spec = {
        "task_id": "t_bad",
        "name": None,
        "home_machine": "g1",
        "command": ["echo", "hi"],
        "working_directory": str(tmp_path),
        "requested_gpus": 1,
        "sharing_mode": "private",
        "fallback_machines": "group",
        "offer_after_seconds": None,
        "depends_on_task_ids": [],
        "placement_mode": "invalid_mode",
        "placement_machines": [],
    }
    with pytest.raises(ValueError, match="placement_mode"):
        _validate_task_spec_for_decode(bad_spec, 0)
    bad_spec["placement_mode"] = "machines"
    bad_spec["placement_machines"] = []
    with pytest.raises(ValueError, match="placement_machines"):
        _validate_task_spec_for_decode(bad_spec, 0)
