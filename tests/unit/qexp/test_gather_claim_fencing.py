"""Unit tests for Wave 3 C1: Gather claim fencing, competitor serialization, and lifecycle retirement."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.lifecycle import TerminalTransition, commit_terminal_transition_locked
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.prelaunch_recovery import _commit_expiry
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.gather import (
    GatherSlotRecord,
    allocate_gather_generation,
    list_gather_slots,
    new_gather_id,
    read_gather_slot,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.locks import gather_slot_lock
from qqtools.plugins.qexp.runtime.paths import attempt_path, gather_generation_path, group_path, shared_paths
from qqtools.plugins.qexp.runtime.queue_contracts import MachineView
from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, new_group, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import ReservationIdentity, attach, reserve
from qqtools.plugins.qexp.runtime.scheduling_mutations import GatherOverlay, set_gather_overlay
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.offline_authority import cancel_task
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate


def _setup_project(
    tmp_path: Path,
    *,
    machines: tuple[str, ...] = ("g1",),
    visible_gpus: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[dict[str, RootConfig], MachineRuntime, str, dict[str, str]]:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    runtime_root = tmp_path.resolve() / "runtime"
    runtime = MachineRuntime(runtime_root)
    initialize_machine(runtime, machines[0])
    init_shared_root(shared, machines[0], runtime_root=runtime.root)
    project_id = read_json(shared / "project" / "identity.json")["project"]["project_id"]

    cfgs: dict[str, RootConfig] = {}
    reg_gens: dict[str, str] = {}
    for idx, machine in enumerate(machines):
        if idx == 0:
            binding = runtime.add_binding(shared, machine)
            proj_paths = runtime.project_paths(project_id)
            cfg = RootConfig.from_canonical_paths(shared, proj, machine, proj_paths["root"])
            reg_gen = binding.generation
        else:
            m_runtime_root = tmp_path.resolve() / f"runtime_{machine}"
            m_runtime = MachineRuntime(m_runtime_root)
            initialize_machine(m_runtime, machine)
            binding = m_runtime.add_binding(shared, machine)
            cfg = RootConfig.from_canonical_paths(shared, proj, machine, m_runtime_root / "projects" / project_id)
            reg_gen = binding.generation

        obs_id = f"obs_{machine}"
        atomic_replace(
            shared_paths(shared)["clock_observations"] / machine / f"{obs_id}.json",
            {
                "clock_observation": {
                    "observation_id": obs_id,
                    "provider": "test",
                    "observed_at": utc_now(),
                    "clock_error_bound_seconds": 1.0,
                }
            },
        )
        publish_machine_snapshots(
            cfg,
            instance_id=f"inst-{machine}",
            pid=1234 + idx,
            agent_mode="primary",
            observed_state="active",
            active_attempt_ids=(),
            visible_gpu_ids=visible_gpus,
            reserved_gpu_ids=(),
            heartbeat_interval_seconds=10.0,
            started_at=utc_now(),
            idle_since_at=utc_now(),
            reservation_summaries=(),
            gpu_policy={"visible_status": "available", "discovery_status": "ok"},
        )
        cfgs[machine] = cfg
        reg_gens[machine] = reg_gen

    return cfgs, runtime, project_id, reg_gens


def _arm_gather_directly(
    cfg: RootConfig,
    *,
    task: TaskRecord,
    target_machine: str,
    project_id: str,
    reg_gen: str,
) -> GatherSlotRecord:
    with authority_locks(cfg, task, gather_machines=(target_machine,)):
        fresh = load_task(cfg, task.task_id)
        gen = allocate_gather_generation(cfg.shared_root, target_machine)
        gid = new_gather_id()
        overlay = GatherOverlay(gather_id=gid, target_machine=target_machine, generation=gen)
        set_gather_overlay(fresh, overlay, bump_ready_generation=True)
        fresh.meta["revision"] += 1
        fresh.meta["updated_at"] = utc_now()
        save_task(cfg, fresh)
        slot = GatherSlotRecord(
            schema_version=1,
            state="active",
            project_id=project_id,
            machine_name=target_machine,
            registration_generation=reg_gen,
            task_id=fresh.task_id,
            group_name=fresh.group_name,
            requested_gpus=int(fresh.spec.requested_gpus or 1),
            gather_id=gid,
            generation=gen,
            created_at=utc_now(),
            created_by_machine=cfg.machine_name,
        )
        write_gather_slot(cfg.shared_root, slot)
        return slot


def _make_candidate_and_offer(
    cfg: RootConfig,
    task: TaskRecord,
    *,
    project_id: str,
    reg_gen: str,
    gpu_ids: tuple[int, ...],
    kind: str = "ready_v3_bucket_entry",
    gather_slot: GatherSlotRecord | None = None,
    group_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    attempt_num = int(task.attempt_control["next_attempt_number"])
    attempt_id = f"{task.task_id}-attempt-{attempt_num}"
    token = int(task.claim_control["fencing_epoch"]) + 1
    lane = "cpu" if task.spec.is_cpu_only else "gpu"
    res_id = f"res_{task.task_id}_{attempt_num}"
    offer = {
        "offer_id": res_id,
        "acquisition_id": f"acq_{task.task_id}_{attempt_num}",
        "reservation_id": res_id,
        "executor_epoch": "e" * 32,
        "request_id": f"req_{task.task_id}_{attempt_num}",
        "project_id": project_id,
        "shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_num,
        "fencing_token": token,
        "lane": lane,
        "gpu_ids": list(gpu_ids),
        "cpu_slots": int(task.spec.requested_cpus or 0) if lane == "cpu" else 0,
        "group_name": task.group_name,
        "group_dispatch_epoch": group_meta["dispatch_epoch"] if group_meta else None,
        "group_worker_set_epoch": group_meta["worker_set_epoch"] if group_meta else None,
        "worker_state_epoch": group_meta["worker_state_epoch"] if group_meta else None,
        "worker_scheduling_role": "primary" if group_meta else None,
        "gpu_limit_gpus": group_meta["gpu_limit_gpus"] if group_meta else None,
        "admitted_as_borrow": False,
    }
    candidate: dict[str, Any] = {
        "scheduling_model": "ranked_queue_v1",
        "kind": kind,
        "task_id": task.task_id,
        "task_revision": int(task.meta["revision"]),
        "ready_generation": int(task.ready_generation),
        "queue_rank": int(task.queue_rank or 0),
        "lane": lane,
        "admission_role": "primary",
        "requested_gpus": int(task.spec.requested_gpus or 0),
        "requested_cpus": int(task.spec.requested_cpus or 0),
        "group_name": task.group_name,
        "attempt_number": attempt_num,
        "attempt_id": attempt_id,
        "fencing_token": token,
    }
    if group_meta:
        candidate.update(
            {
                "group_revision": group_meta["revision"],
                "group_dispatch_epoch": group_meta["dispatch_epoch"],
                "group_worker_set_epoch": group_meta["worker_set_epoch"],
                "worker_state_epoch": group_meta["worker_state_epoch"],
                "worker_scheduling_role": "primary",
                "gpu_limit_gpus": group_meta["gpu_limit_gpus"],
            }
        )
    if kind == "ready_v3_bucket_entry":
        candidate["bucket_key"] = bucket_address_for_task(task).bucket_key
        candidate["bucket_revision"] = 0
    elif kind == "active_gather_target":
        assert gather_slot is not None
        candidate["gather_id"] = gather_slot.gather_id
        candidate["gather_generation"] = gather_slot.generation
    return candidate, offer


def test_dev14_non_target_claim_returns_gather_non_target(tmp_path: Path) -> None:
    cfgs, _rt, project_id, reg_gens = _setup_project(tmp_path, machines=("g1", "g2"))
    task = submit(
        cfgs["g1"],
        ["echo", "non-target"],
        requested_gpus=2,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )
    _arm_gather_directly(cfgs["g1"], task=task, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"])
    gathered = load_task(cfgs["g1"], task.task_id)
    cand, offer = _make_candidate_and_offer(
        cfgs["g2"],
        gathered,
        project_id=project_id,
        reg_gen=reg_gens["g2"],
        gpu_ids=(0, 1),
    )

    res = claim_project_io_candidate(
        cfgs["g2"],
        cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gens["g2"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert res == {"outcome": "no_claim", "reason": "gather_non_target"}


def test_dev15_dev16_target_requires_active_gather_evidence_and_clears_overlay(tmp_path: Path) -> None:
    cfgs, _rt, project_id, reg_gens = _setup_project(tmp_path, machines=("g1",))
    cfg = cfgs["g1"]
    task = submit(cfg, ["echo", "gather-target"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    slot = _arm_gather_directly(cfg, task=task, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"])
    gathered = load_task(cfg, task.task_id)

    # 1. Ordinary ready_v3_bucket_entry evidence must be rejected for an actively gathered Task.
    bad_cand, bad_offer = _make_candidate_and_offer(
        cfg,
        gathered,
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1),
        kind="ready_v3_bucket_entry",
    )
    rejected = claim_project_io_candidate(
        cfg,
        bad_cand,
        bad_offer,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert rejected == {"outcome": "no_claim", "reason": "gather_changed"}
    assert read_gather_slot(cfg.shared_root, "g1") == slot

    # 2. Mismatched gather_generation must also be rejected.
    wrong_gen_cand, wrong_offer = _make_candidate_and_offer(
        cfg,
        gathered,
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1),
        kind="active_gather_target",
        gather_slot=GatherSlotRecord(
            **{**slot.to_dict()["gather"], "generation": slot.generation + 1},
        ),
    )
    rejected_gen = claim_project_io_candidate(
        cfg,
        wrong_gen_cand,
        wrong_offer,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert rejected_gen == {"outcome": "no_claim", "reason": "gather_changed"}

    # 3. Exact active_gather_target evidence commits claim, clears scheduling.gather, and unlinks sidecar.
    good_cand, good_offer = _make_candidate_and_offer(
        cfg,
        gathered,
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1),
        kind="active_gather_target",
        gather_slot=slot,
    )
    claimed = claim_project_io_candidate(
        cfg,
        good_cand,
        good_offer,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert claimed["outcome"] == "claimed"
    after = load_task(cfg, task.task_id)
    assert after.state["projection"] == "running"
    assert after.gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None


def test_pitch03_pitch04_competing_claims_enforced_under_gather_slot_lock(tmp_path: Path) -> None:
    cfgs, _rt, project_id, reg_gens = _setup_project(tmp_path, machines=("g1",), visible_gpus=(0, 1, 2, 3))
    cfg = cfgs["g1"]

    group = new_group("grp1", cfg.machine_name)
    group["group"]["dispatch_state"] = "active"
    group["group"]["worker_set"] = {"g1": new_worker_member(scheduling_role="primary", gpu_limit_gpus=4)}
    atomic_replace(group_path(cfg.shared_root, "grp1"), group)
    group_doc = read_json(group_path(cfg.shared_root, "grp1"))
    group_meta = {
        "revision": group_doc["meta"]["revision"],
        "dispatch_epoch": group_doc["group"]["dispatch_epoch"],
        "worker_set_epoch": group_doc["group"]["worker_set_epoch"],
        "worker_state_epoch": group_doc["group"]["worker_set"]["g1"]["state_epoch"],
        "gpu_limit_gpus": 4,
    }

    t_gather = submit(cfg, ["echo", "wide"], requested_gpus=3, group="grp1", placement={"mode": "group"})
    s_gpu = submit(cfg, ["echo", "comp-gpu"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    s_surplus = submit(cfg, ["echo", "surplus"], requested_gpus=1, placement={"mode": "machines", "machines": ["g1"]})
    s_same_grp = submit(cfg, ["echo", "same-grp"], requested_gpus=1, group="grp1", placement={"mode": "group"})
    s_cpu = submit(
        cfg,
        ["echo", "comp-cpu"],
        requested_gpus=0,
        requested_cpus=1,
        placement={"mode": "machines", "machines": ["g1"]},
    )

    # Pre-observe s_gpu BEFORE Gather is armed.
    cand_s_gpu, offer_s_gpu = _make_candidate_and_offer(
        cfg, s_gpu, project_id=project_id, reg_gen=reg_gens["g1"], gpu_ids=(0, 1)
    )
    # Arm Gather on g1 requiring 3 GPUs (U=4, so U - 2 = 2 < 3 -> s_gpu must be blocked!).
    _arm_gather_directly(cfg, task=t_gather, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"])

    blocked = claim_project_io_candidate(
        cfg,
        cand_s_gpu,
        offer_s_gpu,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert blocked == {"outcome": "no_claim", "reason": "held_by_gather"}

    # With provisional_offer_deducted=True in snapshot (reserved=[0, 1], U=2), s_gpu (w=2) is already deducted
    # so remaining_u = 2 < 3 -> still blocked!
    publish_machine_snapshots(
        cfg,
        instance_id="inst-g1",
        pid=1234,
        agent_mode="primary",
        observed_state="active",
        active_attempt_ids=(),
        visible_gpu_ids=(0, 1, 2, 3),
        reserved_gpu_ids=(0, 1),
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=utc_now(),
        reservation_summaries=(
            {
                "reservation_id": offer_s_gpu["reservation_id"],
                "project_id": project_id,
                "group_name": None,
                "machine_name": "g1",
                "task_id": s_gpu.task_id,
                "attempt_id": cand_s_gpu["attempt_id"],
                "gpu_ids": [0, 1],
                "state": "provisional",
                "admission": "primary",
            },
        ),
        gpu_policy={"visible_status": "available", "discovery_status": "ok"},
    )
    blocked_deducted = claim_project_io_candidate(
        cfg,
        cand_s_gpu,
        offer_s_gpu,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert blocked_deducted == {"outcome": "no_claim", "reason": "held_by_gather"}

    # Reset snapshot to 4 free GPUs; CPU competitor commits unconditionally.
    publish_machine_snapshots(
        cfg,
        instance_id="inst-g1",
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
    cand_cpu, offer_cpu = _make_candidate_and_offer(
        cfg, s_cpu, project_id=project_id, reg_gen=reg_gens["g1"], gpu_ids=()
    )
    res_cpu = claim_project_io_candidate(
        cfg,
        cand_cpu,
        offer_cpu,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert res_cpu["outcome"] == "claimed"

    # Surplus 1-GPU competitor from another/standalone group (U - 1 = 3 >= 3) commits!
    cand_surplus, offer_surplus = _make_candidate_and_offer(
        cfg, s_surplus, project_id=project_id, reg_gen=reg_gens["g1"], gpu_ids=(0,)
    )
    res_surplus = claim_project_io_candidate(
        cfg,
        cand_surplus,
        offer_surplus,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert res_surplus["outcome"] == "claimed"

    # Same-group 1-GPU competitor when group already has 1 GPU used (A=1, w=1, W=3, L=4 -> A+w+W=5 > 4) is blocked!
    publish_machine_snapshots(
        cfg,
        instance_id="inst-g1",
        pid=1234,
        agent_mode="primary",
        observed_state="active",
        active_attempt_ids=(),
        visible_gpu_ids=(0, 1, 2, 3),
        reserved_gpu_ids=(0,),
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=utc_now(),
        reservation_summaries=(
            {
                "reservation_id": "res_existing_grp",
                "project_id": project_id,
                "group_name": "grp1",
                "machine_name": "g1",
                "task_id": "other",
                "attempt_id": "other-attempt-1",
                "gpu_ids": [0],
                "state": "active",
                "admission": "primary",
            },
        ),
        gpu_policy={"visible_status": "available", "discovery_status": "ok"},
    )
    cand_same_grp, offer_same_grp = _make_candidate_and_offer(
        cfg,
        s_same_grp,
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(1,),
        group_meta=group_meta,
    )
    res_same_grp = claim_project_io_candidate(
        cfg,
        cand_same_grp,
        offer_same_grp,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert res_same_grp == {"outcome": "no_claim", "reason": "held_by_gather"}


def test_dev16_terminal_cancel_and_prelaunch_retire_stale_gather_aba_safe(tmp_path: Path) -> None:
    cfgs, _rt, project_id, reg_gens = _setup_project(tmp_path, machines=("g1",))
    cfg = cfgs["g1"]

    # 1. Queued cancellation clears Gather overlay and unlinks matching slot, but never a newer generation.
    t_cancel = submit(cfg, ["echo", "cancel"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    _arm_gather_directly(cfg, task=t_cancel, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"])
    cancelled = cancel_task(cfg, t_cancel.task_id)
    assert cancelled.state["projection"] == "cancelled"
    assert cancelled.gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None

    # 2. Terminal commit defensively clears a stale Gather overlay without unlinking a newer generation.
    t_term = submit(cfg, ["echo", "term"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    t_newer = submit(cfg, ["echo", "newer"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    t_req = submit(cfg, ["echo", "req"], requested_gpus=1, placement={"mode": "machines", "machines": ["g1"]})
    slot_old = _arm_gather_directly(
        cfg, task=t_term, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"]
    )
    t_term_loaded = load_task(cfg, t_term.task_id)
    cand, offer = _make_candidate_and_offer(
        cfg,
        t_term_loaded,
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1),
        kind="active_gather_target",
        gather_slot=slot_old,
    )
    assert (
        claim_project_io_candidate(
            cfg,
            cand,
            offer,
            project_id=project_id,
            registration_generation=reg_gens["g1"],
            admission_role="primary",
            source_revisions={},
            mutation_fence=lambda: None,
        )["outcome"]
        == "claimed"
    )
    # Claim t_req before t_term's terminal transition (which leaves an unlogged terminal attempt in this unit setup).
    t_req_loaded = load_task(cfg, t_req.task_id)
    req_cand, req_offer = _make_candidate_and_offer(
        cfg, t_req_loaded, project_id=project_id, reg_gen=reg_gens["g1"], gpu_ids=(2,)
    )
    res_req = claim_project_io_candidate(
        cfg,
        req_cand,
        req_offer,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert res_req["outcome"] == "claimed", res_req

    # Arm a newer Gather on g1 for t_newer, then inject a stale overlay back onto t_term to test ABA safety.
    slot_new = _arm_gather_directly(
        cfg, task=t_newer, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"]
    )
    assert slot_new.generation > slot_old.generation
    with authority_locks(cfg, t_term_loaded):
        stale_t = load_task(cfg, t_term.task_id)
        stale_t.scheduling["gather"] = slot_old.to_overlay().to_dict()
        save_task(cfg, stale_t)
        res_term = commit_terminal_transition_locked(
            cfg,
            stale_t,
            TerminalTransition(
                stale_t.task_id,
                cand["attempt_id"],
                1,
                cand["fencing_token"],
                "succeeded",
                "completed",
                0,
                frozenset({"running"}),
                frozenset({"claimed", "starting", "running"}),
                "active",
            ),
        )
    assert res_term.outcome == "committed"
    assert load_task(cfg, t_term.task_id).gather_state is None
    # Newer Gather slot MUST survive!
    assert read_gather_slot(cfg.shared_root, "g1") == slot_new

    # 3. Prelaunch requeue defensively clears stale Gather overlay without touching newer generation.
    with authority_locks(cfg, t_req_loaded):
        running_t = load_task(cfg, t_req.task_id)
        running_t.scheduling["gather"] = slot_old.to_overlay().to_dict()
        save_task(cfg, running_t)
        attempt_rec = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, t_req.task_id, 1)))
        claim_rec = dict(running_t.claim_control["active_claim"])
        archive_file = (
            shared_paths(cfg.shared_root)["claim_archive"] / t_req.task_id / f"{req_cand['fencing_token']}.json"
        )
        ok = _commit_expiry(
            cfg,
            running_t,
            claim_rec,
            attempt_rec,
            "lease_expired",
            attempt_path(cfg.shared_root, t_req.task_id, 1),
            archive_file,
            before_mutation=None,
            task_writer=save_task,
        )
    assert ok is True
    assert load_task(cfg, t_req.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") == slot_new


def test_f01_stale_snapshot_denied_by_authoritative_machine_view(tmp_path: Path) -> None:
    """F-01: Authoritative controller machine_view overrides stale advisory gpu.json/summary.json."""
    cfgs, _rt, project_id, reg_gens = _setup_project(tmp_path, machines=("g1",), visible_gpus=(0, 1, 2, 3, 4, 5, 6, 7))
    cfg = cfgs["g1"]

    t_gather = submit(cfg, ["echo", "gather"], requested_gpus=4, placement={"mode": "machines", "machines": ["g1"]})
    _arm_gather_directly(cfg, task=t_gather, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"])

    s_comp = submit(cfg, ["echo", "comp"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    cand, offer = _make_candidate_and_offer(cfg, s_comp, project_id=project_id, reg_gen=reg_gens["g1"], gpu_ids=(0, 1))

    # Stale advisory snapshots report all 8 GPUs free.
    publish_machine_snapshots(
        cfg,
        instance_id="inst-g1",
        pid=1234,
        agent_mode="primary",
        observed_state="active",
        active_attempt_ids=(),
        visible_gpu_ids=(0, 1, 2, 3, 4, 5, 6, 7),
        reserved_gpu_ids=(),
        heartbeat_interval_seconds=10.0,
        started_at=utc_now(),
        idle_since_at=utc_now(),
        reservation_summaries=(),
        gpu_policy={"visible_status": "available", "discovery_status": "ok"},
    )

    # Authoritative controller machine_view shows GPUs 4..7 reserved by another Project,
    # plus S's 2-GPU provisional offer (0, 1), leaving U = 2 < W = 4.
    machine_view = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3, 4, 5, 6, 7),
        reserved_gpus=(0, 1, 4, 5, 6, 7),
        unreserved_gpu_capacity=2,
        provisional_offer_deducted=True,
        provisional_offer_gpus=2,
        provisional_offer_task_id=s_comp.task_id,
        capacity_known=True,
        group_usage_known=True,
    )
    res = claim_project_io_candidate(
        cfg,
        cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
        machine_view=machine_view,
    )
    assert res == {"outcome": "no_claim", "reason": "held_by_gather"}


def test_f02_unreadable_gather_target_task_fails_closed_as_gather_unresolved(tmp_path: Path, monkeypatch: Any) -> None:
    """F-02: Transient OSError reading Gather target Task under lock must return gather_unresolved."""
    import qqtools.plugins.qexp.scheduling.project_io_transitions as transitions_mod

    cfgs, _rt, project_id, reg_gens = _setup_project(tmp_path, machines=("g1",))
    cfg = cfgs["g1"]

    t_gather = submit(cfg, ["echo", "gather"], requested_gpus=4, placement={"mode": "machines", "machines": ["g1"]})
    _arm_gather_directly(cfg, task=t_gather, target_machine="g1", project_id=project_id, reg_gen=reg_gens["g1"])

    s_comp = submit(cfg, ["echo", "comp"], requested_gpus=1, placement={"mode": "machines", "machines": ["g1"]})
    cand, offer = _make_candidate_and_offer(cfg, s_comp, project_id=project_id, reg_gen=reg_gens["g1"], gpu_ids=(0,))

    orig_load_task = transitions_mod.load_task

    def _flaky_load_task(c: RootConfig, tid: str) -> TaskRecord:
        if tid == t_gather.task_id:
            raise OSError("transient storage read error")
        return orig_load_task(c, tid)

    monkeypatch.setattr(transitions_mod, "load_task", _flaky_load_task)
    res = claim_project_io_candidate(
        cfg,
        cand,
        offer,
        project_id=project_id,
        registration_generation=reg_gens["g1"],
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert res == {"outcome": "no_claim", "reason": "gather_unresolved"}


def test_f17_machine_id_with_gen_suffix_allocates_and_lists_cleanly(tmp_path: Path) -> None:
    """F-17: Machine 'g1.gen' slot does not collide with Machine 'g1' generation counter."""
    cfgs, _rt, project_id, reg_gens = _setup_project(tmp_path, machines=("g1", "g1.gen"))
    cfg = cfgs["g1.gen"]
    t = submit(cfg, ["echo", "g"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1.gen"]})

    with gather_slot_lock(cfg.shared_root, "g1"):
        g1_gen = allocate_gather_generation(cfg.shared_root, "g1")
    assert g1_gen == 1
    assert gather_generation_path(cfg.shared_root, "g1").parent.name == "generations"

    slot = _arm_gather_directly(cfg, task=t, target_machine="g1.gen", project_id=project_id, reg_gen=reg_gens["g1.gen"])
    listing = list_gather_slots(cfg.shared_root)
    assert listing.corrupt == ()
    assert listing.slots == (slot,)
