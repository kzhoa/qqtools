"""Unit tests for durable owner incarnation provenance on claims and adopted registrations (D2-C2)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.layout import load_machine_registration, save_machine_registration
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import RankedV1QueueProvider
from qqtools.plugins.qexp.runtime.admission_contexts import ProjectReadContext
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.durable_ownership import transition_attempt_ownership
from qqtools.plugins.qexp.runtime.paths import attempt_path, shared_paths
from qqtools.plugins.qexp.runtime.queue_contracts import MachineView, Selected, SelectionContext
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, utc_now
from qqtools.plugins.qexp.runtime.registration_authority import RegistrationIdentity, registration_write_guard
from qqtools.plugins.qexp.runtime.registration_protocol import validate_registration
from qqtools.plugins.qexp.runtime.running_publication import publish_running_registration
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate


def _setup_ranked_project(tmp_path: Path, machine_name: str = "g1") -> tuple[RootConfig, MachineRuntime, str, str, str]:
    proj = (tmp_path / "proj").resolve()
    proj.mkdir(parents=True, exist_ok=True)
    shared = (proj / ".qexp").resolve()
    runtime = MachineRuntime((tmp_path / f"rt-{machine_name}").resolve())
    initialize_machine(runtime, machine_name)
    init_shared_root(shared, machine_name, runtime_root=runtime.root)
    project_id = read_json(shared / "project" / "identity.json")["project"]["project_id"]
    binding = runtime.add_binding(shared, machine_name)
    proj_paths = runtime.project_paths(project_id)
    cfg = RootConfig.from_canonical_paths(shared, proj, machine_name, proj_paths["root"])

    atomic_replace(
        shared_paths(shared)["clock_observations"] / machine_name / f"obs_{machine_name}.json",
        {
            "clock_observation": {
                "observation_id": f"obs_{machine_name}",
                "provider": "test",
                "observed_at": utc_now(),
                "clock_error_bound_seconds": 1.0,
            }
        },
    )
    publish_machine_snapshots(
        cfg,
        instance_id=f"inst-{machine_name}",
        pid=1234,
        agent_mode="primary",
        observed_state="active",
        active_attempt_ids=(),
        visible_gpu_ids=(0, 1, 2, 3),
        reserved_gpu_ids=(),
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=utc_now(),
        reservation_summaries=(),
        gpu_policy={"visible_status": "available", "discovery_status": "ok"},
    )
    reg = load_machine_registration(cfg)["registration"]
    return cfg, runtime, project_id, binding.generation, reg["runtime_instance_id"]


def _select_and_claim(
    cfg: RootConfig,
    task: TaskRecord,
    *,
    project_id: str,
    reg_gen: str,
    gpu_ids: tuple[int, ...],
) -> dict[str, Any]:
    lane = "cpu" if task.spec.is_cpu_only else "gpu"
    provider = RankedV1QueueProvider()
    mv = MachineView(machine_name=cfg.machine_name, visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    sel_res = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name=cfg.machine_name,
            lane=lane,
            admission_role="primary",
            binding_generation=reg_gen,
            free_capacity=4,
        ),
        mv,
    )
    assert isinstance(sel_res.outcome, Selected)
    cand = sel_res.outcome.candidate
    ev = sel_res.outcome.queue_evidence
    wire_cand: dict[str, Any] = {
        "scheduling_model": ev.get("scheduling_model", "ranked_queue_v1"),
        "kind": ev["kind"],
        "task_id": cand.task_id,
        "task_revision": cand.task_revision,
        "ready_generation": cand.ready_generation,
        "queue_rank": ev["queue_rank"],
        "lane": cand.lane,
        "admission_role": cand.admission_role,
        "requested_gpus": cand.requested_gpus,
        "requested_cpus": cand.requested_cpus,
        "group_name": cand.group_name,
        "attempt_number": cand.attempt_number,
        "attempt_id": cand.attempt_id or f"{task.task_id}-attempt-{cand.attempt_number}",
        "fencing_token": cand.fencing_token,
        "bucket_key": ev["bucket_key"],
        "bucket_revision": ev["bucket_revision"],
    }
    res_id = f"res_{task.task_id}_{cand.attempt_number}"
    offer: dict[str, Any] = {
        "offer_id": res_id,
        "acquisition_id": f"acq_{task.task_id}_{cand.attempt_number}",
        "reservation_id": res_id,
        "executor_epoch": "e" * 32,
        "request_id": f"req_{task.task_id}_{cand.attempt_number}",
        "project_id": project_id,
        "shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "task_id": task.task_id,
        "attempt_id": wire_cand["attempt_id"],
        "attempt_number": cand.attempt_number,
        "fencing_token": cand.fencing_token,
        "lane": lane,
        "gpu_ids": list(gpu_ids),
        "cpu_slots": int(task.spec.requested_cpus or 0) if lane == "cpu" else 0,
        "group_name": task.group_name,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admitted_as_borrow": False,
    }
    return claim_project_io_candidate(
        cfg,
        wire_cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )


@pytest.mark.parametrize(
    ("submit_kwargs", "gpu_ids"),
    [
        ({"requested_gpus": 1}, (0,)),
        ({"requested_gpus": 0, "requested_cpus": 2}, ()),
    ],
    ids=["gpu_lane", "cpu_lane"],
)
def test_claim_persists_owner_incarnation_and_preserves_through_starting_and_running(
    tmp_path: Path,
    submit_kwargs: dict[str, Any],
    gpu_ids: tuple[int, ...],
) -> None:
    cfg, _runtime, project_id, reg_gen, runtime_instance_id = _setup_ranked_project(tmp_path)
    task = submit(cfg, ["echo", "incarnation"], **submit_kwargs)

    result = _select_and_claim(cfg, task, project_id=project_id, reg_gen=reg_gen, gpu_ids=gpu_ids)
    assert result["outcome"] == "claimed"

    # 1. Verify persisted provenance immediately after claim (claimed / bounded_lease).
    claimed_task = load_task(cfg, task.task_id)
    claimed_attempt_raw = read_json(attempt_path(cfg.shared_root, task.task_id, 1))
    claimed_attempt = AttemptRecord.from_dict(claimed_attempt_raw)

    active_claim = claimed_task.claim_control["active_claim"]
    assert active_claim["owner_registration_generation"] == reg_gen
    assert active_claim["owner_runtime_instance_id"] == runtime_instance_id
    assert claimed_attempt.authorization["owner_registration_generation"] == reg_gen
    assert claimed_attempt.authorization["owner_runtime_instance_id"] == runtime_instance_id

    # L1 round-trip via strict from_dict on bounded_lease claim & attempt.
    reloaded_claimed_task = TaskRecord.from_dict(claimed_task.to_dict())
    reloaded_claimed_attempt = AttemptRecord.from_dict(claimed_attempt.to_dict())
    assert reloaded_claimed_task.claim_control["active_claim"]["owner_registration_generation"] == reg_gen
    assert reloaded_claimed_attempt.authorization["owner_runtime_instance_id"] == runtime_instance_id

    # 2. Transition claimed -> starting via durable_ownership.transition_attempt_ownership.
    with authority_locks(cfg, claimed_task):
        locked_task = load_task(cfg, task.task_id)
        locked_attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task.task_id, 1)))
        transition_attempt_ownership(
            cfg,
            locked_task,
            locked_attempt,
            target_phase="starting",
            launch_id="launch-incarnation-1",
            authorized_at=utc_now(),
            task_writer=lambda value: save_task(cfg, value),
            attempt_writer=lambda value: atomic_replace(
                attempt_path(cfg.shared_root, value.task_id, value.attempt_number),
                value.to_dict(),
                verify_inode=False,
            ),
        )

    starting_task = load_task(cfg, task.task_id)
    starting_attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task.task_id, 1)))
    assert starting_task.claim_control["active_claim"]["launch_state"] == "starting"
    assert starting_task.claim_control["active_claim"]["authority_mode"] == "holder_bound"
    assert starting_task.claim_control["active_claim"]["owner_registration_generation"] == reg_gen
    assert starting_task.claim_control["active_claim"]["owner_runtime_instance_id"] == runtime_instance_id
    assert starting_attempt.phase == "starting"
    assert starting_attempt.authorization["owner_registration_generation"] == reg_gen
    assert starting_attempt.authorization["owner_runtime_instance_id"] == runtime_instance_id

    # 3. Transition starting -> running via running_publication.publish_running_registration.
    manifest = tmp_path / "process.json"
    changed = publish_running_registration(
        cfg,
        {
            "task_id": task.task_id,
            "attempt_id": result["attempt_id"],
            "fencing_token": result["fencing_token"],
            "reservation_id": result["reservation_id"],
            "wrapper_pid": 4321,
            "wrapper_start_time_ticks": 100,
            "process_group_id": 4321,
            "process_group_start_time_ticks": 100,
            "process_created_at": utc_now(),
        },
        manifest,
    )
    assert changed is True

    running_task = load_task(cfg, task.task_id)
    running_attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task.task_id, 1)))
    assert running_task.claim_control["active_claim"]["launch_state"] == "running"
    assert running_task.claim_control["active_claim"]["owner_registration_generation"] == reg_gen
    assert running_task.claim_control["active_claim"]["owner_runtime_instance_id"] == runtime_instance_id
    assert running_attempt.phase == "running"
    assert running_attempt.authorization["owner_registration_generation"] == reg_gen
    assert running_attempt.authorization["owner_runtime_instance_id"] == runtime_instance_id

    # L1 round-trip via strict from_dict on holder_bound running claim & attempt.
    reloaded_running_task = TaskRecord.from_dict(running_task.to_dict())
    reloaded_running_attempt = AttemptRecord.from_dict(running_attempt.to_dict())
    assert reloaded_running_task.claim_control["active_claim"]["owner_registration_generation"] == reg_gen
    assert reloaded_running_task.claim_control["active_claim"]["owner_runtime_instance_id"] == runtime_instance_id
    assert reloaded_running_attempt.authorization["owner_registration_generation"] == reg_gen
    assert reloaded_running_attempt.authorization["owner_runtime_instance_id"] == runtime_instance_id


def test_adopt_existing_persists_and_preserves_adoption_provenance(tmp_path: Path) -> None:
    proj = (tmp_path / "proj").resolve()
    proj.mkdir(parents=True, exist_ok=True)
    shared = (proj / ".qexp").resolve()

    # Original machine incarnation registers g2.
    rt_old = MachineRuntime((tmp_path / "rt-old").resolve())
    initialize_machine(rt_old, "g2")
    init_shared_root(shared, "g2", runtime_root=rt_old.root)
    project_id = read_json(shared / "project" / "identity.json")["project"]["project_id"]
    old_binding = rt_old.add_binding(shared, "g2")
    cfg = RootConfig.from_canonical_paths(shared, proj, "g2", rt_old.project_paths(project_id)["root"])

    old_reg = load_machine_registration(cfg)["registration"]
    assert "adopted_from_generation" not in old_reg
    assert "adopted_from_runtime_instance_id" not in old_reg
    assert "adopted_at" not in old_reg

    # Expire old registration so a rebuilt runtime can adopt logical name g2.
    expired_at = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    save_machine_registration(cfg, {"registration": {**old_reg, "eligibility_expires_at": expired_at}})

    # Rebuilt container with fresh MachineRuntime adopts g2.
    rt_new = MachineRuntime((tmp_path / "rt-new").resolve())
    initialize_machine(rt_new, "g2")
    new_binding, created = rt_new.ensure_binding(shared, "g2", adopt_existing=True)
    assert created is True
    assert new_binding.generation != old_binding.generation

    adopted_reg = load_machine_registration(cfg)["registration"]
    assert adopted_reg["generation"] == new_binding.generation
    assert adopted_reg["adopted_from_generation"] == old_reg["generation"]
    assert adopted_reg["adopted_from_runtime_instance_id"] == old_reg["runtime_instance_id"]
    assert isinstance(adopted_reg["adopted_at"], str) and adopted_reg["adopted_at"]
    adopted_at = adopted_reg["adopted_at"]

    # L1 validation: validate_registration accepts additive adoption provenance fields.
    validate_registration(adopted_reg, project_id, cfg)

    # Lease renewal via registration_authority.registration_write_guard preserves adoption provenance.
    new_cfg = RootConfig.from_canonical_paths(shared, proj, "g2", rt_new.project_paths(project_id)["root"])
    identity = RegistrationIdentity(
        project_id=project_id,
        generation=new_binding.generation,
        runtime_id=adopted_reg["runtime_instance_id"],
        runtime_root=str(rt_new.root),
    )
    with registration_write_guard(new_cfg, identity, is_current=lambda: True, force_renewal=True) as renewed:
        assert renewed is not None
        assert renewed["adopted_from_generation"] == old_reg["generation"]
        assert renewed["adopted_from_runtime_instance_id"] == old_reg["runtime_instance_id"]
        assert renewed["adopted_at"] == adopted_at

    after_renewal = load_machine_registration(new_cfg)["registration"]
    assert after_renewal["adopted_from_generation"] == old_reg["generation"]
    assert after_renewal["adopted_from_runtime_instance_id"] == old_reg["runtime_instance_id"]
    assert after_renewal["adopted_at"] == adopted_at
    validate_registration(after_renewal, project_id, new_cfg)

    # Idempotent same-owner same-generation re-enrollment (qexp up / qexp project register)
    # must NEVER erase adoption provenance (Plan R2-2 / Global R2 P2 #3).
    re_binding, re_created = rt_new.ensure_binding(shared, "g2", adopt_existing=False)
    assert re_created is False
    assert re_binding.generation == new_binding.generation

    after_reenroll = load_machine_registration(new_cfg)["registration"]
    assert after_reenroll["generation"] == new_binding.generation
    assert after_reenroll["adopted_from_generation"] == old_reg["generation"]
    assert after_reenroll["adopted_from_runtime_instance_id"] == old_reg["runtime_instance_id"]
    assert after_reenroll["adopted_at"] == adopted_at
    validate_registration(after_reenroll, project_id, new_cfg)

    # Codex P1 #3: Simulate a downgraded v1.4.8 same-owner re-enrollment rewriting registration.json
    # without adopted_from_* forensic keys — validation, liveness, and ownership detection stay accurate.
    from qqtools.plugins.qexp.runtime.machine_observation import observe_machine_liveness
    from qqtools.plugins.qexp.runtime.ownership_observation import observe_claim_ownership

    v148_rewritten = {
        k: v
        for k, v in after_reenroll.items()
        if k not in {"adopted_from_generation", "adopted_from_runtime_instance_id", "adopted_at"}
    }
    save_machine_registration(new_cfg, {"registration": v148_rewritten})
    validate_registration(v148_rewritten, project_id, new_cfg)

    liveness = observe_machine_liveness(new_cfg, "g2")
    assert liveness.registration_status == "eligible"
    assert liveness.registration_generation == new_binding.generation

    stale_claim = {
        "machine_name": "g2",
        "attempt_id": "t-old-attempt-1",
        "authority_mode": "holder_bound",
        "owner_registration_generation": old_reg["generation"],
    }
    obs_stale = observe_claim_ownership(new_cfg, stale_claim)
    assert obs_stale is not None and obs_stale.status == "superseded_registration"

    active_claim = {
        "machine_name": "g2",
        "attempt_id": "t-new-attempt-1",
        "authority_mode": "holder_bound",
        "owner_registration_generation": new_binding.generation,
    }
    obs_active = observe_claim_ownership(new_cfg, active_claim)
    assert obs_active is not None and obs_active.status == "active"
