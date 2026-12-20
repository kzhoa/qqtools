"""Unit tests for Wave 2 Card TG1: Gather arm/ungather controls and synchronous auto-release hooks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.commands.group import change_worker, create_group, group_control
from qqtools.plugins.qexp.commands.task import edit_dependencies, submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, read_gather_slot
from qqtools.plugins.qexp.runtime.operation_store import active_operation_path
from qqtools.plugins.qexp.runtime.paths import (
    gather_generation_path,
    gather_slot_path,
    group_path,
    machine_path,
    machine_registration_path,
    shared_paths,
)
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task, read_ready_v3_state
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.task_queue_controls import (
    arm_task_gather,
    move_tasks,
    pause_tasks,
    resume_tasks,
    set_task_placement,
    ungather_task,
)
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.worker_removal import reconcile_worker_removal


def _make_cfg(tmp_path: Path, machine_name: str = "g1") -> RootConfig:
    cfg = init_shared_root(
        (tmp_path / "proj" / ".qexp").resolve(),
        machine_name,
        runtime_root=(tmp_path / "machine" / machine_name).resolve(),
    )
    return cfg


def _register_machine(
    cfg: RootConfig,
    *,
    machine_name: str = "g1",
    reg_state: str = "eligible",
    reg_generation: str = "reg-gen-1",
    expires_delta: timedelta = timedelta(hours=1),
    heartbeat_delta: timedelta = timedelta(seconds=0),
    heartbeat_interval: float = 10.0,
    writer_capabilities: list[str] | None = None,
    visible_gpu_ids: list[int] | None = None,
    draining_gpu_ids: list[int] | None = None,
    external_vram: dict[str, Any] | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    project_id = read_project_id(cfg.shared_root)
    if not machine_path(cfg.shared_root, machine_name).exists():
        init_shared_root(
            cfg.shared_root,
            machine_name,
            runtime_root=cfg.runtime_root.parent / machine_name,
        )
    reg_payload: dict[str, Any] = {
        "registration": {
            "version": 1,
            "project_id": project_id,
            "shared_root": str(cfg.shared_root),
            "machine_name": machine_name,
            "generation": reg_generation,
            "runtime_instance_id": f"rt-{machine_name}",
            "runtime_root": str(cfg.runtime_root),
            "state": reg_state,
            "eligibility_expires_at": (now + expires_delta).isoformat().replace("+00:00", "Z"),
            "recovery_prepared": True,
        }
    }
    atomic_replace(machine_registration_path(cfg.shared_root, machine_name), reg_payload)

    caps = [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY] if writer_capabilities is None else writer_capabilities
    v_ids = [0, 1, 2, 3] if visible_gpu_ids is None else visible_gpu_ids
    policy: dict[str, Any] = {
        "visible_status": "available" if v_ids else "empty",
        "visible_gpu_ids": v_ids,
        "draining_gpu_ids": list(draining_gpu_ids or ()),
    }
    if external_vram is not None:
        policy["external_vram"] = external_vram
    agent_path = shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json"
    atomic_replace(
        agent_path,
        {
            "agent": {
                "machine_name": machine_name,
                "instance_id": f"inst-{machine_name}",
                "pid": 12345,
                "configured_mode": "active",
                "observed_state": "idle",
                "started_at": (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": (now + heartbeat_delta).isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": heartbeat_interval,
                "registration_generation": reg_generation,
                "writer_capabilities": caps,
                "gpu_policy": policy,
            }
        },
    )


def test_arm_gather_validation_matrix_and_idempotency(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, machine_name="g1", visible_gpu_ids=[0, 1, 2, 3])
    _register_machine(cfg, machine_name="g2", visible_gpu_ids=[0, 1, 2, 3])
    create_group(cfg, "grp1", workers=["g1", "g2"])

    # 1. CPU-only task rejected
    cpu_task = submit(
        cfg,
        ["echo", "cpu"],
        requested_gpus=0,
        requested_cpus=1,
        placement={"mode": "machines", "machines": ["g1"]},
    )
    res_cpu = arm_task_gather(cfg, cpu_task.task_id, "g1")
    assert res_cpu["counts"]["failed"] == 1
    assert res_cpu["failed"][0]["reason"] == "cpu_only_task"

    # 2. Paused task rejected
    t_paused = submit(cfg, ["echo", "p"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    pause_tasks(cfg, [t_paused.task_id])
    res_paused = arm_task_gather(cfg, t_paused.task_id, "g1")
    assert res_paused["failed"][0]["reason"] == "task_paused"

    # 3. Dependency-not-ready rejected
    t_dep = submit(
        cfg,
        ["echo", "dep"],
        requested_gpus=2,
        depends_on_task_ids=[t_paused.task_id],
        placement={"mode": "machines", "machines": ["g1"]},
    )
    res_dep = arm_task_gather(cfg, t_dep.task_id, "g1")
    assert res_dep["failed"][0]["reason"] == "dependency_not_ready"

    # 4. Non-queued task rejected
    t_run = submit(cfg, ["echo", "r"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    t_run_rec = load_task(cfg, t_run.task_id)
    t_run_rec.state["projection"] = "running"
    save_task(cfg, t_run_rec)
    res_run = arm_task_gather(cfg, t_run.task_id, "g1")
    assert res_run["failed"][0]["reason"] == "not_unclaimed_queued"

    # 5. Active cleanup rejected
    t_clean = submit(cfg, ["echo", "c"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    t_clean_rec = load_task(cfg, t_clean.task_id)
    t_clean_rec.control["cleanup_operation_id"] = "cln-1"
    save_task(cfg, t_clean_rec)
    res_clean = arm_task_gather(cfg, t_clean.task_id, "g1")
    assert res_clean["failed"][0]["reason"] == "cleanup_in_progress"

    # 6. Placement ineligible suggests `qexp task placement set`
    t_place = submit(cfg, ["echo", "pl"], requested_gpus=2, placement={"mode": "machines", "machines": ["g2"]})
    res_place = arm_task_gather(cfg, t_place.task_id, "g1")
    assert res_place["failed"][0]["reason"] == "placement_ineligible"
    assert "qexp task placement set" in res_place["failed"][0]["message"]

    # 7. Grouped task validations: paused group, draining worker, borrow worker, gpu_limit < W
    t_grp = submit(cfg, ["echo", "g"], requested_gpus=4, group="grp1")
    group_control(cfg, "grp1", "pause")
    assert arm_task_gather(cfg, t_grp.task_id, "g1")["failed"][0]["reason"] == "group_paused"
    group_control(cfg, "grp1", "resume")

    change_worker(cfg, "grp1", "g1", "drain")
    assert arm_task_gather(cfg, t_grp.task_id, "g1")["failed"][0]["reason"] == "worker_not_active"
    change_worker(cfg, "grp1", "g1", "resume")

    change_worker(cfg, "grp1", "g1", "set", role="borrow")
    assert arm_task_gather(cfg, t_grp.task_id, "g1")["failed"][0]["reason"] == "borrow_worker_forbidden"
    change_worker(cfg, "grp1", "g1", "set", role="primary")

    change_worker(cfg, "grp1", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)
    assert arm_task_gather(cfg, t_grp.task_id, "g1")["failed"][0]["reason"] == "worker_gpu_limit_exceeded"
    change_worker(cfg, "grp1", "g1", "set", gpu_limit_gpus=None, has_gpu_limit=True)

    # 8. Target capability & capacity & external VRAM
    _register_machine(cfg, machine_name="g_nocap", writer_capabilities=[RANKED_QUEUE_CAPABILITY])
    t_solo = submit(
        cfg, ["echo", "solo"], requested_gpus=4, placement={"mode": "machines", "machines": ["g1", "g2", "g_nocap"]}
    )
    assert arm_task_gather(cfg, t_solo.task_id, "g_nocap")["failed"][0]["reason"] == "missing_gather_capability"

    _register_machine(cfg, machine_name="g1", visible_gpu_ids=[0, 1, 2, 3], draining_gpu_ids=[3])
    assert arm_task_gather(cfg, t_solo.task_id, "g1")["failed"][0]["reason"] == "infeasible"

    _register_machine(
        cfg,
        machine_name="g1",
        visible_gpu_ids=[0, 1, 2, 3],
        external_vram={"status": "available", "policy": "skip-busy", "blocked_gpu_ids": [0]},
    )
    assert arm_task_gather(cfg, t_solo.task_id, "g1")["failed"][0]["reason"] == "external_vram_busy"

    # Restore g1 capacity and test --dry-run is strictly side-effect free
    _register_machine(cfg, machine_name="g1", visible_gpu_ids=[0, 1, 2, 3])
    dry_res = arm_task_gather(cfg, t_solo.task_id, "g1", dry_run=True)
    assert dry_res["counts"]["accepted"] == 1
    assert not gather_slot_path(cfg.shared_root, "g1").exists()
    assert not gather_generation_path(cfg.shared_root, "g1").exists()
    assert load_task(cfg, t_solo.task_id).gather_state is None

    # 9. Arm standalone task + idempotent re-arm + cross-machine/cross-task conflicts
    before_task = load_task(cfg, t_solo.task_id)
    rev_before = read_ready_v3_state(cfg)["index_revision"]
    arm_res = arm_task_gather(cfg, t_solo.task_id, "g1")
    assert arm_res["counts"]["accepted"] == 1
    after_task = load_task(cfg, t_solo.task_id)
    assert after_task.gather_target == "g1"
    assert after_task.ready_generation == before_task.ready_generation + 1
    assert after_task.meta["revision"] == before_task.meta["revision"] + 1
    slot = read_gather_slot(cfg.shared_root, "g1")
    assert slot is not None
    assert slot.state == "active"
    assert slot.task_id == t_solo.task_id
    assert slot.group_name is None

    # Verify ready_v3 index advanced
    assert read_ready_v3_state(cfg)["index_revision"] > rev_before

    # Idempotent re-arm
    rearm_res = arm_task_gather(cfg, t_solo.task_id, "g1")
    assert rearm_res["counts"]["skipped"] == 1
    assert rearm_res["skipped"][0]["reason"] == "already_gathered"
    assert load_task(cfg, t_solo.task_id).ready_generation == after_task.ready_generation

    # Conflict: same task on g2
    conflict_g2 = arm_task_gather(cfg, t_solo.task_id, "g2")
    assert conflict_g2["counts"]["failed"] == 1
    assert conflict_g2["failed"][0]["reason"] == "task_already_gathered"

    # Conflict: another task on g1 names active occupant
    conflict_t2 = arm_task_gather(cfg, t_grp.task_id, "g1")
    assert conflict_t2["counts"]["failed"] == 1
    assert conflict_t2["failed"][0]["reason"] == "machine_already_gathered"
    assert conflict_t2["failed"][0]["active_task_id"] == t_solo.task_id

    # Ungather dry-run and real ungather
    dry_ungather = ungather_task(cfg, t_solo.task_id, dry_run=True)
    assert dry_ungather["counts"]["accepted"] == 1
    assert load_task(cfg, t_solo.task_id).gather_state is not None

    ungather_res = ungather_task(cfg, t_solo.task_id)
    assert ungather_res["counts"]["accepted"] == 1
    assert load_task(cfg, t_solo.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
    assert ungather_task(cfg, t_solo.task_id)["counts"]["skipped"] == 1

    # Arm grouped task succeeds
    grp_arm = arm_task_gather(cfg, t_grp.task_id, "g1")
    assert grp_arm["counts"]["accepted"] == 1
    grp_slot = read_gather_slot(cfg.shared_root, "g1")
    assert grp_slot is not None and grp_slot.group_name == "grp1"


def test_task_controls_and_dependencies_gather_hooks(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, machine_name="g1", visible_gpu_ids=[0, 1, 2, 3])
    _register_machine(cfg, machine_name="g2", visible_gpu_ids=[0, 1, 2, 3])

    t1 = submit(cfg, ["echo", "1"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1", "g2"]})
    t2 = submit(cfg, ["echo", "2"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1", "g2"]})

    # 1. Pause clears Gather in single coordinated transition + unlinks slot; resume never resurrects
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    before_pause = load_task(cfg, t1.task_id)
    pause_tasks(cfg, [t1.task_id])
    after_pause = load_task(cfg, t1.task_id)
    assert after_pause.is_paused
    assert after_pause.gather_state is None
    assert after_pause.ready_generation == before_pause.ready_generation + 1
    assert after_pause.meta["revision"] == before_pause.meta["revision"] + 1
    assert read_gather_slot(cfg.shared_root, "g1") is None

    resume_tasks(cfg, [t1.task_id])
    assert load_task(cfg, t1.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None

    # 2. Placement set: retain when g1 stays eligible, clear in single transition when g1 excluded
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    set_task_placement(cfg, [t1.task_id], mode="machines", machines=["g1"])
    assert load_task(cfg, t1.task_id).gather_target == "g1"
    assert read_gather_slot(cfg.shared_root, "g1") is not None

    before_exclude = load_task(cfg, t1.task_id)
    set_task_placement(cfg, [t1.task_id], mode="machines", machines=["g2"])
    after_exclude = load_task(cfg, t1.task_id)
    assert after_exclude.gather_state is None
    assert after_exclude.ready_generation == before_exclude.ready_generation + 1
    assert after_exclude.meta["revision"] == before_exclude.meta["revision"] + 1
    assert read_gather_slot(cfg.shared_root, "g1") is None

    # 3. Move preserves Gather and latest rank; preserves DEV-21 explicit-argument order
    set_task_placement(cfg, [t1.task_id], mode="machines", machines=["g1", "g2"])
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    move_res = move_tasks(cfg, [t2.task_id, t1.task_id], position="front")
    assert move_res["counts"]["accepted"] == 2
    t2_after_move = load_task(cfg, t2.task_id)
    t1_after_move = load_task(cfg, t1.task_id)
    assert t2_after_move.queue_rank < t1_after_move.queue_rank
    assert t1_after_move.gather_target == "g1"
    assert read_gather_slot(cfg.shared_root, "g1") is not None

    # 4. Dependency add/replace making Task non-ready clears Gather + unlinks slot
    pause_tasks(cfg, [t2.task_id])
    before_dep = load_task(cfg, t1.task_id)
    edit_dependencies(cfg, t1.task_id, [t2.task_id], action="add")
    after_dep = load_task(cfg, t1.task_id)
    assert after_dep.gather_state is None
    assert after_dep.ready_generation == before_dep.ready_generation + 1
    assert read_gather_slot(cfg.shared_root, "g1") is None

    # Dependency replace with ready task preserves Gather; replace with non-ready clears Gather
    t3 = submit(cfg, ["echo", "3"], requested_gpus=1, placement={"mode": "machines", "machines": ["g1"]})
    t3_rec = load_task(cfg, t3.task_id)
    t3_rec.state["projection"] = "succeeded"
    save_task(cfg, t3_rec)

    edit_dependencies(cfg, t1.task_id, [t3.task_id], action="replace")
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    edit_dependencies(cfg, t1.task_id, [t2.task_id], action="replace")
    assert load_task(cfg, t1.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None


def test_group_and_worker_gather_auto_release_hooks(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, machine_name="g1", visible_gpu_ids=[0, 1, 2, 3])
    _register_machine(cfg, machine_name="g2", visible_gpu_ids=[0, 1, 2, 3])
    create_group(cfg, "grp", workers=["g1", "g2"])

    t1 = submit(cfg, ["echo", "t1"], requested_gpus=2, group="grp")
    t2 = submit(cfg, ["echo", "t2"], requested_gpus=2, group="grp")

    # Multi-Machine Gather release on group pause
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    assert arm_task_gather(cfg, t2.task_id, "g2")["counts"]["accepted"] == 1
    group_control(cfg, "grp", "pause")
    assert load_task(cfg, t1.task_id).gather_state is None
    assert load_task(cfg, t2.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
    assert read_gather_slot(cfg.shared_root, "g2") is None
    group_control(cfg, "grp", "resume")

    # Worker drain releases Gather on that worker
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    change_worker(cfg, "grp", "g1", "drain")
    assert load_task(cfg, t1.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
    change_worker(cfg, "grp", "g1", "resume")

    # Worker set --role borrow releases Gather
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    change_worker(cfg, "grp", "g1", "set", role="borrow")
    assert load_task(cfg, t1.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
    change_worker(cfg, "grp", "g1", "set", role="primary")

    # Worker set --gpu-limit-gpus < W releases Gather; >= W preserves
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    change_worker(cfg, "grp", "g1", "set", gpu_limit_gpus=2, has_gpu_limit=True)
    assert load_task(cfg, t1.task_id).gather_target == "g1"
    change_worker(cfg, "grp", "g1", "set", gpu_limit_gpus=1, has_gpu_limit=True)
    assert load_task(cfg, t1.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
    change_worker(cfg, "grp", "g1", "set", gpu_limit_gpus=None, has_gpu_limit=True)

    # Worker remove + worker_removal.py replay
    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    rm_res = change_worker(cfg, "grp", "g1", "remove")
    assert load_task(cfg, t1.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
    op_id = rm_res["worker_control"]["operation_id"]
    op_path = active_operation_path(cfg, "group_control", op_id)
    if op_path.exists():
        reconcile_worker_removal(cfg, op_path, "grp")
    assert read_gather_slot(cfg.shared_root, "g1") is None

    # Group cancel barrier releases Gather on remaining worker g2
    assert arm_task_gather(cfg, t2.task_id, "g2")["counts"]["accepted"] == 1
    group_control(cfg, "grp", "cancel")
    assert load_task(cfg, t2.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g2") is None
    assert read_json(group_path(cfg.shared_root, "grp"))["group"]["cancellation_barriers"]


def test_f02_unreadable_occupant_f16_idempotent_under_vram_and_f17_bounded_group_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.runtime import gather as gather_mod
    from qqtools.plugins.qexp.runtime.paths import task_path

    cfg = _make_cfg(tmp_path)
    _register_machine(cfg, machine_name="g1", reg_generation="gen-1", visible_gpu_ids=[0, 1, 2, 3])
    _register_machine(cfg, machine_name="g2", reg_generation="gen-2", visible_gpu_ids=[0, 1, 2, 3])
    create_group(cfg, "grp", workers=["g1"])

    t_occ = submit(cfg, ["echo", "occ"], name="occ", requested_gpus=2, group="grp")
    t_new = submit(cfg, ["echo", "new"], name="new", requested_gpus=2, group="grp")
    assert arm_task_gather(cfg, t_occ.task_id, "g1")["counts"]["accepted"] == 1

    # F-16: Re-arming identical active Gather under external_vram_busy returns unchanged (skipped).
    _register_machine(
        cfg,
        machine_name="g1",
        reg_generation="gen-1",
        visible_gpu_ids=[0, 1, 2, 3],
        external_vram={
            "policy": "skip-busy",
            "status": "available",
            "gpus": {"0": {"busy": True}, "1": {"busy": True}, "2": {"busy": True}},
        },
    )
    rearm_dry = arm_task_gather(cfg, t_occ.task_id, "g1", dry_run=True)
    assert rearm_dry["counts"]["skipped"] == 1
    assert rearm_dry["skipped"][0]["reason"] == "already_gathered"
    rearm_real = arm_task_gather(cfg, t_occ.task_id, "g1", dry_run=False)
    assert rearm_real["counts"]["skipped"] == 1
    assert rearm_real["skipped"][0]["reason"] == "already_gathered"

    # Restore clean GPU state for F-02 & F-17 checks.
    _register_machine(cfg, machine_name="g1", reg_generation="gen-1", visible_gpu_ids=[0, 1, 2, 3])

    # F-17 / PITCH-11: Group pause must enumerate ONLY the Group's Worker set, never list_gather_slots.
    monkeypatch.setattr(
        gather_mod,
        "list_gather_slots",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("list_gather_slots must not be called")),
    )
    group_control(cfg, "grp", "pause")
    assert load_task(cfg, t_occ.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
    group_control(cfg, "grp", "resume")

    # F-02: Unreadable occupant Task fails closed without overwriting or unlinking the slot.
    assert arm_task_gather(cfg, t_occ.task_id, "g1")["counts"]["accepted"] == 1
    occ_path = task_path(cfg.shared_root, t_occ.task_id)
    occ_backup = occ_path.read_text(encoding="utf-8")
    occ_path.write_text("{corrupt json", encoding="utf-8")
    try:
        dry_fail = arm_task_gather(cfg, t_new.task_id, "g1", dry_run=True)
        assert dry_fail["counts"]["failed"] == 1
        assert dry_fail["failed"][0]["reason"] == "gather_occupant_unreadable"

        real_fail = arm_task_gather(cfg, t_new.task_id, "g1", dry_run=False)
        assert real_fail["counts"]["failed"] == 1
        assert real_fail["failed"][0]["reason"] == "gather_occupant_unreadable"
        slot_after = read_gather_slot(cfg.shared_root, "g1")
        assert slot_after is not None and slot_after.task_id == t_occ.task_id
    finally:
        occ_path.write_text(occ_backup, encoding="utf-8")


@pytest.mark.parametrize("fault", ["checkpoint", "edge", "completion"])
def test_nested_pre_replace_preserves_ready_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from qqtools.plugins.qexp.runtime import dependency_projection as projection
    from qqtools.plugins.qexp.runtime import project_activation as activation
    from qqtools.plugins.qexp.runtime.gather_recovery import reconcile_gather_slot
    from qqtools.plugins.qexp.runtime.locks import dependency_lock
    from qqtools.plugins.qexp.runtime.ready_v3.store import (
        list_dirty_markers,
        recover_dirty_markers,
        verify_ranked_bucket_membership,
    )
    from qqtools.plugins.qexp.runtime.store import AtomicReplaceError

    cfg = _make_cfg(tmp_path)
    child = submit(cfg, ["echo", "child"], requested_gpus=1)
    if fault != "checkpoint":
        _register_machine(cfg, machine_name="g1", visible_gpu_ids=[0, 1])
        parent = submit(cfg, ["echo", "parent"], requested_gpus=1)
        pause_tasks(cfg, [parent.task_id])
        assert arm_task_gather(cfg, child.task_id, "g1")["counts"]["accepted"] == 1
    before = load_task(cfg, child.task_id)
    error = AtomicReplaceError("pre_replace", OSError(fault))

    def fail_nested_write(path, value, **kwargs):
        if fault == "checkpoint" and path == activation.activation_checkpoint_path(cfg.shared_root):
            raise error
        if fault == "edge" and path.stem in {child.task_id, parent.task_id}:
            raise error
        if fault == "completion" and value.get("dependency_projection", {}).get("state") == "active":
            raise error
        return atomic_replace(path, value, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(activation if fault == "checkpoint" else projection, "atomic_replace", fail_nested_write)
        with pytest.raises(AtomicReplaceError) as caught:
            if fault == "checkpoint":
                move_tasks(cfg, [child.task_id], position="back")
            else:
                edit_dependencies(cfg, child.task_id, [parent.task_id], action="add")
        assert caught.value is error

    after = load_task(cfg, child.task_id)
    assert after.ready_generation == before.ready_generation + 1
    (marker,) = list_dirty_markers(cfg)
    assert read_json(marker)["dirty"]["task_ids"] == [child.task_id]
    if fault == "checkpoint":
        activation.recover_project_activation(cfg.shared_root)
    else:
        assert after.depends_on_task_ids == [parent.task_id]
        assert after.gather_state is None
        assert read_gather_slot(cfg.shared_root, "g1") is not None
        assert projection.read_projection_state(cfg)["state"] == "degraded"
        for _ in range(20):
            with dependency_lock(cfg.shared_root):
                if projection.advance_rebuild(cfg, max_items=1)["state"] == "complete":
                    break
        assert projection.projected_dependents(cfg, parent.task_id) == [child.task_id]

    assert recover_dirty_markers(cfg) == 1
    assert recover_dirty_markers(cfg) == 0
    for task, expected in ((before, False), (after, True)):
        assert (
            verify_ranked_bucket_membership(
                cfg,
                bucket_address_for_task(task).bucket_key,
                task_id=task.task_id,
                queue_rank=task.queue_rank,
                ready_gen=task.ready_generation,
            )
            is expected
        )
    if fault != "checkpoint":
        reconcile_gather_slot(cfg, "g1")
        assert read_gather_slot(cfg.shared_root, "g1") is None
        resume_tasks(cfg, [parent.task_id])
        assert arm_task_gather(cfg, parent.task_id, "g1")["counts"]["accepted"] == 1
        newer = read_gather_slot(cfg.shared_root, "g1")
        reconcile_gather_slot(cfg, "g1")
        assert read_gather_slot(cfg.shared_root, "g1") == newer
    assert load_task(cfg, child.task_id).to_dict() == after.to_dict()


@pytest.mark.parametrize("fault", ["lock", "unlink"])
def test_group_cancel_interruption_preserves_exact_gather_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from qqtools.plugins.qexp.runtime import gather, locks
    from qqtools.plugins.qexp.runtime.gather_recovery import reconcile_gather_slot
    from qqtools.plugins.qexp.runtime.group_cancellation import _apply_group_cancel_locked
    from qqtools.plugins.qexp.runtime.ready_v3.store import list_dirty_markers, recover_dirty_markers

    cfg = _make_cfg(tmp_path)
    _register_machine(cfg, machine_name="g1", visible_gpu_ids=[0, 1])
    create_group(cfg, "grp", workers=["g1"])
    task = submit(cfg, ["echo", "member"], requested_gpus=1, group="grp")
    assert arm_task_gather(cfg, task.task_id, "g1")["counts"]["accepted"] == 1
    slot = read_gather_slot(cfg.shared_root, "g1")
    assert slot is not None
    before = load_task(cfg, task.task_id)
    interrupt = KeyboardInterrupt(fault)

    def stop(*args, **kwargs):
        raise interrupt

    with monkeypatch.context() as patch:
        if fault == "lock":
            patch.setattr(locks, "gather_slot_lock", stop)
        else:
            patch.setattr(gather, "unlink_gather_slot_if_matches", stop)
        # The public barrier normally releases Gather before the member cancellation step.
        with locks.schema_writer_lock(cfg), locks.sorted_group_task_locks(cfg.shared_root, ["grp"], [task.task_id]):
            with pytest.raises(KeyboardInterrupt) as caught:
                _apply_group_cancel_locked(
                    cfg, load_task(cfg, task.task_id), {"operation_id": "cancel-test", "terminate_running": False}
                )
        assert caught.value is interrupt

    assert read_gather_slot(cfg.shared_root, "g1") == slot
    current = load_task(cfg, task.task_id)
    if fault == "lock":
        assert current.to_dict() == before.to_dict()
        (marker,) = list_dirty_markers(cfg)
        assert read_json(marker)["dirty"]["task_ids"] == [task.task_id]
        assert recover_dirty_markers(cfg) == 1
    else:
        assert current.state["projection"] == "cancelled"
        assert current.gather_state is None
        assert not list_dirty_markers(cfg)
        assert reconcile_gather_slot(cfg, "g1").action == "unlinked_stale_lookup"
        assert read_gather_slot(cfg.shared_root, "g1") is None
    assert recover_dirty_markers(cfg) == 0


def test_ordinary_edit_dependencies_edge_sync_failure_keeps_projection_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.commands import task as task_commands
    from qqtools.plugins.qexp.runtime import dependency_projection as projection
    from qqtools.plugins.qexp.runtime.locks import dependency_lock

    cfg = _make_cfg(tmp_path)
    parent = submit(cfg, ["echo", "parent"], requested_gpus=1)
    child = submit(cfg, ["echo", "child"], requested_gpus=1)
    sync_error = OSError("edge_sync_failed")

    def fail_sync(*_args, **_kwargs) -> None:
        raise sync_error

    with monkeypatch.context() as patch:
        patch.setattr(task_commands, "synchronize_task_edges", fail_sync)
        with pytest.raises(OSError) as caught:
            edit_dependencies(cfg, child.task_id, [parent.task_id], action="add")
        assert caught.value is sync_error

    assert load_task(cfg, child.task_id).depends_on_task_ids == [parent.task_id]
    assert projection.read_projection_state(cfg)["state"] == "degraded"
    for _ in range(20):
        with dependency_lock(cfg.shared_root):
            if projection.advance_rebuild(cfg, max_items=1)["state"] == "complete":
                break
    assert projection.read_projection_state(cfg)["state"] == "active"
    assert projection.projected_dependents(cfg, parent.task_id) == [child.task_id]
