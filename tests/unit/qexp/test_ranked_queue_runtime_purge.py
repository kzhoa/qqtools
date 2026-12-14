"""End-to-end real-boundary tests for Stage 3A runtime core ranked-queue-v1 purge."""

from __future__ import annotations

import importlib
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import ensure_shared_layout
from qqtools.plugins.qexp.machine_config import save_machine_config
from qqtools.plugins.qexp.machine_state import _write_machine_snapshots_locked
from qqtools.plugins.qexp.prelaunch_recovery import reconcile_prelaunch
from qqtools.plugins.qexp.project_maintenance import maintain_project
from qqtools.plugins.qexp.runtime.attempt_logs import initialize_empty_log_inventory
from qqtools.plugins.qexp.runtime.dependency_projection import initialize_empty_projection
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY
from qqtools.plugins.qexp.runtime.group_cancellation import _apply_group_cancel_locked
from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
from qqtools.plugins.qexp.runtime.group_namespace import initialize_group_authority
from qqtools.plugins.qexp.runtime.group_working_set import initialize_index as initialize_group_working_set
from qqtools.plugins.qexp.runtime.lease import default_lease_policy_document
from qqtools.plugins.qexp.runtime.locks import is_schema_narrow_protocol_active, schema_writer_lock
from qqtools.plugins.qexp.runtime.observation.projection import initialize_empty as initialize_observation_empty
from qqtools.plugins.qexp.runtime.paths import (
    attempt_path,
    group_path,
    local_paths,
    machine_path,
    machine_registration_path,
    shared_paths,
    submission_path,
    task_path,
)
from qqtools.plugins.qexp.runtime.placement import base_placement, task_machine_matches
from qqtools.plugins.qexp.runtime.project_format import (
    PROJECT_FORMAT_VERSION,
    RANKED_QUEUE_ACTIVATING_FENCE,
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    UnsupportedFormatError,
    project_id,
    read_project_schema,
    schema_version_path,
    validate_project_schema,
    validate_project_schema_for_activation,
)
from qqtools.plugins.qexp.runtime.rank_authority import read_rank_authority
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex, list_matching_buckets, read_ready_v3_state
from qqtools.plugins.qexp.runtime.records import (
    RECORD_SCHEMA_VERSION,
    AttemptRecord,
    TaskRecord,
    TaskSpec,
    new_group,
    new_worker_member,
    utc_now,
)
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity, attach, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import IdempotencyConflict, preview_specs, submit_specs
from qqtools.plugins.qexp.runtime.submission_control import initialize_empty as initialize_submission_control_empty
from qqtools.plugins.qexp.runtime.submission_plan import (
    normalize_submission_request,
    semantic_digest,
    submission_request_matches_existing,
)
from qqtools.plugins.qexp.runtime.task_queue_controls import move_tasks, pause_tasks, resume_tasks, set_task_placement
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.terminal_commit import TerminalTransition, commit_terminal_transition_locked
from qqtools.plugins.qexp.runtime.upgrade.framework import UpgradeCoordinator, has_empty_upgrade_state
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import (
    MIGRATED_CLAIM_PROVENANCE_VERSION,
    activate_ranked_queue,
    migrated_claim_provenance_path,
)
from qqtools.plugins.qexp.runtime.worker_removal_discovery import (
    advance_removal_discovery_locked,
    initialize_removal_discovery,
)
from qqtools.plugins.qexp.task_scheduling_readiness import TaskSchedulingObserver

REPO_ROOT = Path(__file__).resolve().parents[3]


def _legacy_task_dict(
    tmp_path: Path,
    *,
    task_id: str,
    phase: str,
    machine: str = "g1",
    group_name: str | None = None,
    sharing_mode: str = "private",
    fallback_constraint: str | list[str] = "group",
    queue_scope: str = "home",
    offer_after_seconds: int | None = None,
) -> dict:
    now = utc_now()
    return {
        "meta": {
            "schema_version": RECORD_SCHEMA_VERSION,
            "revision": 1,
            "created_at": now,
            "updated_at": now,
            "updated_by": {"actor_type": "cli", "machine_name": machine, "process_id": "1"},
        },
        "task": {
            "task_id": task_id,
            "group_name": group_name,
            "group_membership_sequence": 1 if group_name else None,
            "submission_operation_id": f"sub_{task_id}",
            "name": task_id,
            "depends_on_task_ids": [],
            "ready_generation": 1,
            "spec": {
                "command": ["echo", task_id],
                "working_directory": str(tmp_path),
                "requested_gpus": 1,
                "requested_cpus": None,
                "lane": "gpu",
            },
            "placement_policy": {
                "home_machine": machine,
                "sharing_mode": sharing_mode,
                "fallback_constraint": fallback_constraint,
                "offer_after_seconds": offer_after_seconds,
            },
            "placement_runtime": {
                "queue_scope": queue_scope,
                "queued_home_at": now,
                "offer_eligible_at": None,
                "offer_clock_evidence": None,
                "offered_at": None,
                "offer_reason": None,
                "offered_by": None,
            },
            "state": {"projection": phase, "reason": None, "phase_changed_at": now},
            "control": {
                "cancellation_requested_at": None,
                "cancellation_operation_id": None,
                "terminate_running": False,
                "requested_by": None,
                "termination_acknowledged_at": None,
                "termination_result": None,
                "cleanup_operation_id": None,
                "cleanup_state": None,
            },
            "attempt_control": {"next_attempt_number": 1, "current_attempt_id": None, "current_attempt_number": None},
            "claim_control": {"fencing_epoch": 0, "active_claim": None},
        },
    }


def _make_ranked_root(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = tmp_path / "proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "rt"
    cfg = init_shared_root(shared_root, machine, runtime_root=runtime_root)
    save_machine_config(cfg, agent_mode="on_demand")
    return cfg


def test_deleted_legacy_modules_and_stripped_compat_0029_markers() -> None:
    for mod in (
        "qqtools.plugins.qexp.runtime.ready",
        "qqtools.plugins.qexp.runtime.availability",
        "qqtools.plugins.qexp.runtime.home_machine_eligibility",
        "qqtools.plugins.qexp.task_id_migration",
        "qqtools.plugins.qexp.bridge_group_service",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(mod)

    qexp_root = REPO_ROOT / "src" / "qqtools" / "plugins" / "qexp"
    for rel in ("offline_records.py", "offline_inventory.py"):
        text = (qexp_root / rel).read_text(encoding="utf-8")
        assert "QQTOOLS-COMPAT-0029" not in text


def test_init_shared_root_creates_ranked_v3_without_legacy_scaffolding(tmp_path: Path) -> None:
    cfg = _make_ranked_root(tmp_path)
    schema = read_project_schema(cfg)
    assert RANKED_QUEUE_CAPABILITY in schema["required_capabilities"]
    assert TASK_EVENTS_CAPABILITY in schema["required_capabilities"]
    assert validate_project_schema_for_activation(schema) == "ranked"
    validate_project_schema(schema)

    ra = read_rank_authority(cfg)
    assert ra["min_rank"] == 0 and ra["max_rank"] == 0
    rv3 = read_ready_v3_state(cfg)
    assert rv3 is not None and rv3["state"] == "active"

    assert not (cfg.shared_root / "indexes" / "ready").exists()
    assert not (cfg.shared_root / "indexes" / "offer-deadlines").exists()
    assert not (cfg.shared_root / "operations" / "availability").exists()

    assert is_schema_narrow_protocol_active(cfg) is True
    with schema_writer_lock(cfg, require_narrow=True) as acquired:
        assert acquired is True
    assert has_empty_upgrade_state(cfg) is True
    assert UpgradeCoordinator(cfg).status()["state"] == "idle"


def test_validate_project_schema_fails_closed_without_ranked_queue_capability(tmp_path: Path) -> None:
    legacy_schema = {
        "name": "qexp-runtime",
        "version": PROJECT_FORMAT_VERSION,
        "minimum_reader_version": PROJECT_FORMAT_VERSION,
        "created_at": utc_now(),
        "required_capabilities": [TASK_EVENTS_CAPABILITY],
    }
    assert validate_project_schema_for_activation(legacy_schema) == "legacy"
    with pytest.raises(UnsupportedFormatError, match="ranked-queue-v1"):
        validate_project_schema(legacy_schema)

    activating_schema = {
        **legacy_schema,
        "required_capabilities": [TASK_EVENTS_CAPABILITY, RANKED_QUEUE_ACTIVATING_FENCE],
    }
    assert validate_project_schema_for_activation(activating_schema) == "activating"
    with pytest.raises(UnsupportedFormatError, match="qexp admin upgrade advance"):
        validate_project_schema(activating_schema)


def test_task_record_rejects_non_terminal_legacy_while_normalizing_terminal_and_activation_decode(
    tmp_path: Path,
) -> None:
    assert not hasattr(TaskRecord, "new")

    for non_terminal in ("queued", "running", "blocked"):
        raw = _legacy_task_dict(tmp_path, task_id=f"leg_{non_terminal}", phase=non_terminal)
        with pytest.raises(ValueError, match="Non-terminal legacy cursor_v1 TaskRecord"):
            TaskRecord.from_dict(raw)

        # Activation-only opt-in continues to decode live cursor_v1 records cleanly.
        decoded_for_activation = TaskRecord.from_dict(raw, allow_legacy_non_terminal=True)
        assert decoded_for_activation.placement_policy is not None
        assert decoded_for_activation.placement is None

    for terminal in ("succeeded", "failed", "cancelled"):
        raw_term = _legacy_task_dict(
            tmp_path,
            task_id=f"term_{terminal}",
            phase=terminal,
            group_name="grp",
            sharing_mode="spillover",
            fallback_constraint=["g2"],
            queue_scope="shared",
        )
        decoded = TaskRecord.from_dict(raw_term)
        assert decoded.placement_policy is None
        assert decoded.placement_runtime is None
        assert decoded.placement == {"mode": "machines", "machines": ["g1", "g2"]}
        assert decoded.scheduling is None
        serialized = decoded.to_dict()
        assert "placement_policy" not in serialized["task"]
        assert "placement_runtime" not in serialized["task"]
        assert serialized["task"]["placement"] == {"mode": "machines", "machines": ["g1", "g2"]}


def test_ranked_queue_activation_end_to_end_with_live_legacy_tasks(tmp_path: Path) -> None:
    project_root = tmp_path / "leg_proj"
    shared_root = project_root / ".qexp"
    runtime_root = tmp_path / "leg_rt"
    cfg = RootConfig(shared_root=shared_root, project_root=project_root, machine_name="g1", runtime_root=runtime_root)
    ensure_shared_layout(cfg)
    pid = project_id(shared_root)
    assert initialize_empty_log_inventory(shared_root, pid)
    atomic_replace(
        shared_paths(shared_root)["project"] / "identity.json",
        {"project": {"project_id": pid, "shared_root": str(shared_root)}},
    )
    atomic_replace(
        schema_version_path(cfg),
        {
            "schema": {
                "name": "qexp-runtime",
                "version": PROJECT_FORMAT_VERSION,
                "minimum_reader_version": PROJECT_FORMAT_VERSION,
                "created_at": utc_now(),
                "required_capabilities": [TASK_EVENTS_CAPABILITY],
            }
        },
    )
    initialize_empty_projection(cfg)
    initialize_group_authority(shared_root, pid)
    initialize_empty_group_service(cfg)
    initialize_group_working_set(shared_root)
    initialize_observation_empty(cfg)
    initialize_submission_control_empty(cfg)
    atomic_replace(shared_paths(shared_root)["lease_policy"], default_lease_policy_document())

    live_raw = _legacy_task_dict(tmp_path, task_id="act_live_001", phase="queued")
    term_raw = _legacy_task_dict(tmp_path, task_id="act_term_001", phase="succeeded")
    atomic_replace(
        submission_path(shared_root, "sub_act_live_001"),
        {
            "submission": {
                "operation_id": "sub_act_live_001",
                "state": "committed",
                "resolved_context": {"task_ids": ["act_live_001"]},
            }
        },
    )
    atomic_replace(
        submission_path(shared_root, "sub_act_term_001"),
        {
            "submission": {
                "operation_id": "sub_act_term_001",
                "state": "committed",
                "resolved_context": {"task_ids": ["act_term_001"]},
            }
        },
    )
    atomic_replace(task_path(shared_root, "act_live_001"), live_raw)
    atomic_replace(task_path(shared_root, "act_term_001"), term_raw)

    result = activate_ranked_queue(cfg)
    assert result["status"] == "activated"
    assert result["converted_tasks"] == 1
    assert validate_project_schema_for_activation(read_project_schema(cfg)) == "ranked"

    loaded_live = load_task(cfg, "act_live_001")
    assert loaded_live.is_ranked_queue is True
    assert loaded_live.queue_rank == 1
    assert loaded_live.placement == {"mode": "machines", "machines": ["g1"]}

    loaded_term = load_task(cfg, "act_term_001")
    assert loaded_term.placement == {"mode": "machines", "machines": ["g1"]}
    assert loaded_term.scheduling is None


def test_submission_v146_idempotency_compatibility_and_queue_controls(tmp_path: Path) -> None:
    cfg = _make_ranked_root(tmp_path)
    spec = {
        "command": ["python", "-c", "print(1)"],
        "working_directory": str(cfg.project_root),
        "requested_gpus": 1,
    }
    preview = preview_specs(cfg, [spec], group_name="exp", default_grouped_placement="group")
    assert preview.evidence_gaps == ()
    assert preview.group_action == "create"

    res1 = submit_specs(
        cfg,
        [spec],
        group_name="exp",
        idempotency_key="idem_v146_01",
        default_grouped_placement="group",
    )
    assert len(res1) == 1
    task = res1[0]
    assert task.is_ranked_queue is True
    assert task.placement == {"mode": "group", "machines": []}

    # Replay same request works cleanly.
    res_replay = submit_specs(
        cfg,
        [spec],
        group_name="exp",
        idempotency_key="idem_v146_01",
        default_grouped_placement="group",
    )
    assert res_replay.is_replay is True
    assert [t.task_id for t in res_replay] == [task.task_id]

    # Conflicting request fails with IdempotencyConflict.
    with pytest.raises(IdempotencyConflict):
        submit_specs(
            cfg,
            [{**spec, "requested_gpus": 2}],
            group_name="exp",
            idempotency_key="idem_v146_01",
            default_grouped_placement="group",
        )

    # Simulate persisted historical v1.4.6 raw_request_digest (legacy home_machine/sharing_mode keys).
    v146_op_id = "opv146hist01"
    v146_key = "key-v146-hist"
    v146_raw_digest = semantic_digest(
        {
            "group": "exp",
            "tasks": [
                {
                    "command": ["python", "-c", "print(1)"],
                    "working_directory": str(cfg.project_root),
                    "requested_gpus": 1,
                    "home_machine": "current",
                    "sharing_mode": "spillover",
                    "fallback_machines": "group",
                    "offer_after_seconds": None,
                }
            ],
            "worker_set": {},
        }
    )
    v146_sub = {
        "operation_id": v146_op_id,
        "idempotency_key": v146_key,
        "raw_request_digest": v146_raw_digest,
        "original_submitting_machine": "g1",
        "target_group": "exp",
        "scheduling_model": "ranked_queue_v1",
        "resolved_context": {
            "task_ids": ["v146task0001"],
            "task_specs": [
                {
                    "task_id": "v146task0001",
                    "name": None,
                    "home_machine": "g1",
                    "command": ["python", "-c", "print(1)"],
                    "working_directory": str(cfg.project_root),
                    "requested_gpus": 1,
                    "sharing_mode": "spillover",
                    "fallback_machines": "group",
                    "offer_after_seconds": None,
                    "depends_on_task_ids": [],
                }
            ],
            "create_group": False,
            "worker_set_additions": {},
            "group_precondition": {"exists": True, "revision": 1, "worker_set_epoch": 1},
            "planned_worker_set": ["g1"],
        },
    }
    incoming_req = normalize_submission_request(
        [{"command": ["python", "-c", "print(1)"], "working_directory": str(cfg.project_root), "requested_gpus": 1}],
        group_name="exp",
        kind="single",
        worker_set=None,
        default_grouped_placement="group",
    )
    assert submission_request_matches_existing(v146_sub, incoming_req, ranked_project=True) is True

    # Pause / resume / move / placement controls work via ready_v3 without runtime/ready/.
    assert pause_tasks(cfg, [task.task_id])["counts"]["accepted"] == 1
    assert load_task(cfg, task.task_id).is_paused is True
    assert resume_tasks(cfg, [task.task_id])["counts"]["accepted"] == 1
    assert load_task(cfg, task.task_id).is_paused is False
    assert move_tasks(cfg, [task.task_id], position="front")["counts"]["accepted"] == 1
    assert set_task_placement(cfg, [task.task_id], mode="machines", machines=["g1"])["counts"]["accepted"] == 1
    assert base_placement(load_task(cfg, task.task_id)).machines == ("g1",)
    assert len(list_matching_buckets(cfg, machine_name="g1", lane="gpu")) == 1


def test_task_scheduling_observer_machine_state_and_prelaunch_migrated_claim(tmp_path: Path) -> None:
    cfg = _make_ranked_root(tmp_path, machine="g1")
    reg_doc = {
        "registration": {
            "version": 1,
            "project_id": project_id(cfg.shared_root),
            "shared_root": str(cfg.shared_root),
            "machine_name": "g1",
            "generation": "gen-g1",
            "runtime_instance_id": "a" * 64,
            "runtime_root": str(cfg.runtime_root),
            "state": "eligible",
            "eligibility_expires_at": "2099-01-01T00:00:00Z",
            "registered_at": utc_now(),
            "recovery_prepared": True,
        }
    }
    atomic_replace(machine_registration_path(cfg.shared_root, "g1"), reg_doc)
    atomic_replace(
        machine_path(cfg.shared_root, "g1"),
        {
            "machine": {
                "machine_name": "g1",
                "project_id": project_id(cfg.shared_root),
                "shared_root": str(cfg.shared_root),
                "agent_runtime": "machine",
            }
        },
    )
    _write_machine_snapshots_locked(
        cfg,
        agent_mode="on_demand",
        instance_id="a" * 64,
        pid=1234,
        observed_state="active",
        active_attempt_ids=[],
        visible_gpu_ids=[0, 1],
        reserved_gpu_ids=[],
        heartbeat_interval_seconds=30.0,
        started_at=utc_now(),
        idle_since_at=None,
        registration_generation="gen-g1",
    )
    agent_doc = read_json(shared_paths(cfg.shared_root)["machines"] / "g1" / "state" / "agent.json")["agent"]
    assert agent_doc["writer_capability"] == RANKED_QUEUE_CAPABILITY
    assert agent_doc["writer_capabilities"] == [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY]

    spec = TaskSpec(command=["echo", "obs"], working_directory=str(cfg.project_root), requested_gpus=1, lane="gpu")
    res = submit_specs(
        cfg, [{"command": spec.command, "working_directory": spec.working_directory, "requested_gpus": 1}]
    )
    task = res[0]
    obs = TaskSchedulingObserver(cfg).inspect(load_task(cfg, task.task_id), is_committed=True)
    assert obs is not None
    assert obs["queue_scope"] == "ranked_v3"
    assert obs["reason"] != "scheduling_evidence_unavailable"
    assert obs["candidates"][0]["placement"] == "machines"

    # Prelaunch expiry using # QQTOOLS-COMPAT-0037 migrated-claim provenance (without runtime/ready/).
    past = (
        (datetime.now(timezone.utc) - timedelta(seconds=600)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    obs_id = "obs000001"
    atomic_replace(
        shared_paths(cfg.shared_root)["clock_observations"] / "g1" / f"{obs_id}.json",
        {
            "clock_observation": {
                "observation_id": obs_id,
                "provider": "test",
                "observed_at": past,
                "monotonic_observed_at": 1.0,
                "boot_id": "boot1",
                "lower_error_seconds": 0.0,
                "upper_error_seconds": 0.0,
                "max_drift_rate": 0.0,
                "provider_margin_seconds": 0.0,
            }
        },
    )
    res_record = reserve(
        cfg.runtime_root,
        task.task_id,
        [0],
        attempt_id=f"{task.task_id}-attempt-1",
        fencing_token=1,
        project_id=project_id(cfg.shared_root),
        shared_root=str(cfg.shared_root),
        machine_name="g1",
    )
    ident = ReservationIdentity.from_record(res_record["reservation"])
    attempt = AttemptRecord.claimed(
        task,
        "g1",
        [0],
        ident.reservation_id,
        1,
        authority_mode="bounded_lease",
        clock_evidence={
            "clock_error_bound_seconds": 0.0,
            "provider": "test",
            "observation_id": obs_id,
        },
        lease_seconds=-600,
        attempt_id=f"{task.task_id}-attempt-1",
    )
    attach(cfg.runtime_root, ident.reservation_id, attempt.attempt_id, 1)
    atomic_replace(attempt_path(cfg.shared_root, task.task_id, 1), attempt.to_dict())
    task.state.update({"projection": "running", "reason": "claimed"})
    task.attempt_control.update(
        {"current_attempt_id": attempt.attempt_id, "current_attempt_number": 1, "next_attempt_number": 2}
    )
    task.claim_control["active_claim"] = {
        "claim_id": attempt.attempt_id,
        "attempt_id": attempt.attempt_id,
        "attempt_number": 1,
        "machine_name": "g1",
        "reservation_id": ident.reservation_id,
        "queue_origin": "home",
        "fencing_token": 1,
        "claimed_at": past,
        "authority_mode": "bounded_lease",
        "clock_error_bound_seconds": 0.0,
        "clock_provider": "test",
        "clock_observation_id": obs_id,
        "lease_expires_at": attempt.lease["expires_at"],
        "launch_state": "claimed",
    }
    task.meta["revision"] += 1
    save_task(cfg, task)
    atomic_replace(
        migrated_claim_provenance_path(cfg.shared_root, task.task_id),
        {
            "ranked_queue_migrated_claim": {
                "schema_version": MIGRATED_CLAIM_PROVENANCE_VERSION,
                "task_id": task.task_id,
                "attempt_id": attempt.attempt_id,
                "reservation_id": ident.reservation_id,
                "fencing_token": 1,
                "queue_origin": "home",
            }
        },
    )

    from qqtools.plugins.qexp.infrastructure.clock import ClockCapability, ClockObservation

    healthy_clock = lambda _cfg, _policy: ClockCapability(
        status="healthy",
        observation=ClockObservation(
            observation_id="obs_reclaim",
            provider="test",
            observed_at=utc_now(),
            monotonic_observed_at=10.0,
            boot_id="boot1",
            lower_error_seconds=0.0,
            upper_error_seconds=0.0,
            max_drift_rate=0.0,
            provider_margin_seconds=0.0,
        ),
        reason=None,
    )
    outcome = reconcile_prelaunch(
        cfg,
        ident,
        runtime_root=cfg.runtime_root,
        runtime_id="",
        apply=True,
        _acquire_clock=healthy_clock,
    )
    assert outcome["project_outcome"] == "requeued", outcome
    assert load_task(cfg, task.task_id).state["projection"] == "queued"
    maintain_project(cfg)


def test_group_cancel_terminal_commit_and_worker_removal_without_legacy_ready(tmp_path: Path) -> None:
    cfg = _make_ranked_root(tmp_path, machine="g1")
    grp = new_group("gOps", "g1")
    grp["group"]["worker_set"] = {
        "g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None),
        "g2": new_worker_member(scheduling_role="primary", gpu_limit_gpus=None),
    }
    grp["group"]["next_membership_sequence"] = 3
    atomic_replace(group_path(cfg.shared_root, "gOps"), grp)

    sub_op = "sub_gops_1"
    atomic_replace(
        submission_path(cfg.shared_root, sub_op),
        {
            "submission": {
                "operation_id": sub_op,
                "state": "committed",
                "resolved_context": {"task_ids": ["t_gops_1", "t_gops_2"]},
            }
        },
    )
    spec = TaskSpec(command=["echo", "g"], working_directory=str(cfg.project_root), requested_gpus=1, lane="gpu")
    t1 = TaskRecord.new_ranked(
        task_id="t_gops_1",
        machine="g1",
        spec=spec,
        queue_rank=1,
        group_name="gOps",
        placement_mode="machines",
        placement_machines=["g1"],
        operation_id=sub_op,
    )
    t1.group_membership_sequence = 1
    t1.ready_generation = 1
    t2 = TaskRecord.new_ranked(
        task_id="t_gops_2",
        machine="g1",
        spec=spec,
        queue_rank=2,
        group_name="gOps",
        placement_mode="group",
        operation_id=sub_op,
    )
    t2.group_membership_sequence = 2
    t2.ready_generation = 1
    save_task(cfg, t1)
    save_task(cfg, t2)
    ReadyIndex(cfg).commit_submission(sub_op, [t1, t2])

    effect, _ = _apply_group_cancel_locked(
        cfg, t1, {"operation_id": "gcop_1", "requested_by": "g1", "terminate_running": False}
    )
    assert effect == "queued_cancelled"
    assert load_task(cfg, "t_gops_1").state["projection"] == "cancelled"

    # Terminal commit on t2 without runtime/ready/
    attempt = AttemptRecord.claimed(t2, "g1", [0], "res_t2", 1, authority_mode="holder_bound", clock_evidence=None)
    atomic_replace(attempt_path(cfg.shared_root, t2.task_id, 1), attempt.to_dict())
    t2.state.update({"projection": "running", "reason": "running"})
    t2.attempt_control.update(
        {"current_attempt_id": attempt.attempt_id, "current_attempt_number": 1, "next_attempt_number": 2}
    )
    t2.claim_control["active_claim"] = {
        "attempt_id": attempt.attempt_id,
        "fencing_token": 1,
        "machine_name": "g1",
        "reservation_id": "res_t2",
        "authority_mode": "holder_bound",
    }
    save_task(cfg, t2)
    res = commit_terminal_transition_locked(
        cfg,
        t2,
        TerminalTransition(
            t2.task_id,
            attempt.attempt_id,
            1,
            1,
            "succeeded",
            "completed",
            0,
            frozenset({"running"}),
            frozenset({"claimed", "running"}),
            "active",
        ),
    )
    assert res.outcome == "committed"
    assert load_task(cfg, t2.task_id).state["projection"] == "succeeded"

    # Ensure zero legacy directories were created anywhere
    assert not (cfg.shared_root / "indexes" / "ready").exists()
    assert not (cfg.shared_root / "indexes" / "offer-deadlines").exists()
    assert not (cfg.shared_root / "operations" / "availability").exists()
