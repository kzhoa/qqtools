"""Unit tests for Wave 2 L1 Gather reconciliation matrix and rollout contracts."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.gather import (
    GATHER_WRITER_CAPABILITY,
    GatherSlotRecord,
    new_gather_id,
    read_gather_slot,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.gather_recovery import reconcile_gather_slot, reconcile_gather_slots
from qqtools.plugins.qexp.runtime.group_namespace import group_directory
from qqtools.plugins.qexp.runtime.paths import machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.scheduling_mutations import GatherOverlay, build_placement, build_scheduling
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _make_cfg(tmp_path: Path, machine_name: str = "g2") -> RootConfig:
    cfg = init_shared_root(
        (tmp_path / "proj" / ".qexp").resolve(),
        machine_name,
        runtime_root=(tmp_path / "machine" / machine_name).resolve(),
    )
    activate_ranked_queue(cfg)
    return cfg


def _write_target_state(
    cfg: RootConfig,
    *,
    machine_name: str = "g1",
    now: datetime | None = None,
    reg_state: str = "eligible",
    reg_generation: str = "reg-gen-1",
    agent_reg_generation: str | None = None,
    gpu_reg_generation: str | None = None,
    expires_delta: timedelta = timedelta(hours=1),
    heartbeat_delta: timedelta = timedelta(seconds=0),
    heartbeat_interval: float = 10.0,
    visible_gpus: list[int] | None = None,
    draining_gpus: list[int] | None = None,
    external_busy_gpus: list[int] | None = None,
    capacity_known: bool = True,
    gpu_observed_delta: timedelta = timedelta(seconds=0),
) -> datetime:
    ref_now = now or datetime(2026, 12, 14, 7, 0, 0, tzinfo=timezone.utc)
    project_id = read_project_id(cfg.shared_root)
    reg_payload: dict[str, Any] = {
        "registration": {
            "version": 1,
            "project_id": project_id,
            "shared_root": str(cfg.shared_root),
            "machine_name": machine_name,
            "generation": reg_generation,
            "runtime_instance_id": f"rt-{machine_name}",
            "runtime_root": str(cfg.runtime_root.parent / machine_name),
            "state": reg_state,
            "eligibility_expires_at": (ref_now + expires_delta).isoformat().replace("+00:00", "Z"),
            "recovery_prepared": True,
        }
    }
    if reg_state == "retired":
        reg_payload["registration"].update(
            {
                "retired_generation": reg_generation,
                "retired_at": ref_now.isoformat().replace("+00:00", "Z"),
                "retired_by_machine": "g2",
                "retired_reason": "operator_retire",
            }
        )
    elif reg_state == "superseded":
        reg_payload["registration"]["superseded_by_generation"] = f"{reg_generation}-next"
    atomic_replace(machine_registration_path(cfg.shared_root, machine_name), reg_payload)

    vis = [0, 1, 2, 3] if visible_gpus is None else visible_gpus
    drain = [] if draining_gpus is None else draining_gpus
    busy = [] if external_busy_gpus is None else external_busy_gpus
    ext_vram = (
        {
            "policy": "skip-busy",
            "status": "available",
            "blocked_gpu_ids": busy,
        }
        if busy
        else None
    )
    gpu_policy: dict[str, Any] = {
        "visible_status": "available" if vis else "empty",
        "visible_gpu_ids": vis,
        "draining_gpu_ids": drain,
    }
    if ext_vram is not None:
        gpu_policy["external_vram"] = ext_vram

    state_dir = shared_paths(cfg.shared_root)["machines"] / machine_name / "state"
    atomic_replace(
        state_dir / "agent.json",
        {
            "agent": {
                "machine_name": machine_name,
                "instance_id": f"inst-{machine_name}",
                "pid": 12345,
                "configured_mode": "active",
                "observed_state": "idle",
                "started_at": (ref_now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": (ref_now + heartbeat_delta).isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": heartbeat_interval,
                "registration_generation": agent_reg_generation or reg_generation,
                "writer_capabilities": [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
                "gpu_policy": gpu_policy,
            }
        },
    )
    atomic_replace(
        state_dir / "gpu.json",
        {
            "gpu": {
                "observed_at": (ref_now + gpu_observed_delta).isoformat().replace("+00:00", "Z"),
                "registration_generation": gpu_reg_generation or reg_generation,
                "visible_gpus": vis,
                "draining_gpus": drain,
                "capacity_known": capacity_known,
                "gpu_policy": gpu_policy,
            }
        },
    )
    return ref_now


def _write_group(
    cfg: RootConfig,
    group_name: str,
    *,
    dispatch_state: str = "active",
    worker_state: str = "active",
    scheduling_role: str = "primary",
    gpu_limit_gpus: int | None = None,
    machine_name: str = "g1",
) -> None:
    atomic_replace(
        group_directory(cfg.shared_root) / f"{group_name}.json",
        {
            "group": {
                "schema_version": 1,
                "group_name": group_name,
                "dispatch_state": dispatch_state,
                "worker_set": {
                    machine_name: {
                        "state": worker_state,
                        "scheduling_role": scheduling_role,
                        "gpu_limit_gpus": gpu_limit_gpus,
                    }
                },
            }
        },
    )


def _write_task_and_slot(
    cfg: RootConfig,
    *,
    task_id: str = "task01",
    machine_name: str = "g1",
    group_name: str | None = None,
    requested_gpus: int = 4,
    slot_state: str = "active",
    gather_id: str | None = None,
    generation: int = 1,
    reg_generation: str = "reg-gen-1",
    projection: str = "queued",
    paused: bool = False,
    placement_machines: tuple[str, ...] = ("g1", "g2"),
    attach_overlay: bool = True,
    depends_on: list[str] | None = None,
) -> tuple[TaskRecord, GatherSlotRecord]:
    gid = gather_id or new_gather_id()
    overlay = GatherOverlay(gather_id=gid, target_machine=machine_name, generation=generation)
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine="g2",
        spec=TaskSpec(
            command=["python", "-c", "pass"],
            working_directory=str(cfg.shared_root.parent),
            lane="gpu" if requested_gpus > 0 else "cpu",
            requested_gpus=requested_gpus,
        ),
        queue_rank=1000,
        group_name=group_name,
        depends_on_task_ids=depends_on or [],
        placement_mode="machines",
        placement_machines=list(placement_machines),
        paused=paused,
        gather=overlay.to_dict() if attach_overlay else None,
        name=task_id,
    )
    task.state["projection"] = projection
    save_task(cfg, task)
    if projection == "queued" and not paused:
        ReadyIndex(cfg).rebuild()

    slot = GatherSlotRecord(
        schema_version=1,
        state=slot_state,  # type: ignore[arg-type]
        project_id=read_project_id(cfg.shared_root),
        machine_name=machine_name,
        registration_generation=reg_generation,
        task_id=task_id,
        group_name=group_name,
        requested_gpus=max(1, requested_gpus),
        gather_id=gid,
        generation=generation,
        created_at="2026-12-14T06:00:00Z",
        created_by_machine="g2",
    )
    write_gather_slot(cfg.shared_root, slot)
    return task, slot


def test_arming_matching_finalizes_to_active_and_abandoned_unlinks(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    now = _write_target_state(cfg, machine_name="g1")
    task, slot = _write_task_and_slot(cfg, task_id="task_arm_ok", machine_name="g1", slot_state="arming")

    outcome = reconcile_gather_slot(cfg, "g1", now_utc=now)
    assert outcome.action == "finalized_active"
    assert outcome.mutated is True
    updated_slot = read_gather_slot(cfg.shared_root, "g1")
    assert updated_slot is not None
    assert updated_slot.state == "active"
    assert updated_slot.gather_id == slot.gather_id

    # Abandoned arming (Task has no matching overlay) -> unlinked without mutating Task.
    _write_target_state(cfg, machine_name="g3", now=now)
    task2, slot2 = _write_task_and_slot(
        cfg,
        task_id="task_arm_abandoned",
        machine_name="g3",
        slot_state="arming",
        attach_overlay=False,
        placement_machines=("g3",),
    )
    outcome2 = reconcile_gather_slot(cfg, "g3", now_utc=now)
    assert outcome2.action == "unlinked_abandoned_arming"
    assert outcome2.mutated is True
    assert read_gather_slot(cfg.shared_root, "g3") is None
    assert load_task(cfg, task2.task_id).gather_state is None


def test_stale_active_lookup_and_aba_generation_protection(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    now = _write_target_state(cfg, machine_name="g1")

    # Task has a NEWER generation (generation=2) than the stale slot (generation=1) -> unlink slot, keep newer Task overlay!
    newer_id = new_gather_id()
    task, _ = _write_task_and_slot(
        cfg,
        task_id="task_aba",
        machine_name="g1",
        generation=2,
        gather_id=newer_id,
    )
    stale_slot = GatherSlotRecord(
        schema_version=1,
        state="active",
        project_id=read_project_id(cfg.shared_root),
        machine_name="g1",
        registration_generation="reg-gen-1",
        task_id="task_aba",
        group_name=None,
        requested_gpus=4,
        gather_id=new_gather_id(),
        generation=1,
        created_at="2026-12-14T05:55:00Z",
        created_by_machine="g2",
    )
    write_gather_slot(cfg.shared_root, stale_slot)

    outcome = reconcile_gather_slot(cfg, "g1", now_utc=now)
    assert outcome.action == "unlinked_stale_lookup"
    assert outcome.mutated is True
    assert read_gather_slot(cfg.shared_root, "g1") is None
    reloaded = load_task(cfg, "task_aba")
    assert reloaded.gather_state is not None
    assert reloaded.gather_state["gather_id"] == newer_id
    assert reloaded.gather_state["generation"] == 2

    # Claimed / terminal / paused / non-ready Tasks with matching overlay -> authoritative clear + unlink.
    for idx, (proj, paused, deps) in enumerate(
        [
            ("running", False, None),
            ("succeeded", False, None),
            ("cancelled", False, None),
            ("queued", True, None),
            ("queued", False, ["missing_dep"]),
        ]
    ):
        machine = f"m{idx}"
        _write_target_state(cfg, machine_name=machine, now=now)
        tid = f"task_ineligible_{idx}"
        _write_task_and_slot(
            cfg,
            task_id=tid,
            machine_name=machine,
            projection=proj,
            paused=paused,
            placement_machines=(machine,),
            depends_on=deps,
        )
        res = reconcile_gather_slot(cfg, machine, now_utc=now)
        assert res.action == "released_ineligible_task"
        assert res.mutated is True
        assert read_gather_slot(cfg.shared_root, machine) is None
        assert load_task(cfg, tid).gather_state is None


@pytest.mark.parametrize(
    ("reg_state", "expires_delta", "reg_gen", "slot_reg_gen"),
    [
        ("eligible", timedelta(seconds=-5), "reg-gen-1", "reg-gen-1"),
        ("retired", timedelta(hours=1), "reg-gen-1", "reg-gen-1"),
        ("eligible", timedelta(hours=1), "reg-gen-2", "reg-gen-1"),
    ],
)
def test_confirmed_target_offline_releases_authoritatively(
    tmp_path: Path,
    reg_state: str,
    expires_delta: timedelta,
    reg_gen: str,
    slot_reg_gen: str,
) -> None:
    cfg = _make_cfg(tmp_path)
    now = _write_target_state(
        cfg,
        machine_name="g1",
        reg_state=reg_state,
        reg_generation=reg_gen,
        expires_delta=expires_delta,
    )
    task, _ = _write_task_and_slot(
        cfg,
        task_id="task_offline",
        machine_name="g1",
        reg_generation=slot_reg_gen,
    )
    before_rev = task.meta["revision"]
    before_ready_gen = task.ready_generation

    outcome = reconcile_gather_slot(cfg, "g1", now_utc=now)
    assert outcome.action == "released_target_offline"
    assert outcome.reason == "gather_released_target_offline"
    assert outcome.mutated is True
    assert read_gather_slot(cfg.shared_root, "g1") is None

    after = load_task(cfg, "task_offline")
    assert after.gather_state is None
    assert after.meta["revision"] == before_rev + 1
    assert after.ready_generation == before_ready_gen + 1


def test_permanent_infeasibility_releases_gather(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    now = _write_target_state(cfg, machine_name="g1", visible_gpus=[0, 1, 2, 3])

    # 1. Placement excludes M
    _write_task_and_slot(cfg, task_id="t_place", machine_name="g1", placement_machines=("g2",))
    res = reconcile_gather_slot(cfg, "g1", now_utc=now)
    assert res.action == "released_infeasible"
    assert res.reason == "gather_released_infeasible"
    assert load_task(cfg, "t_place").gather_state is None

    # 2. Group paused
    _write_group(cfg, "grp_paused", dispatch_state="paused")
    _write_task_and_slot(cfg, task_id="t_grp_paused", machine_name="g1", group_name="grp_paused")
    assert reconcile_gather_slot(cfg, "g1", now_utc=now).reason == "gather_released_infeasible"

    # 3. Worker draining / removing
    _write_group(cfg, "grp_drain", worker_state="draining")
    _write_task_and_slot(cfg, task_id="t_drain", machine_name="g1", group_name="grp_drain")
    assert reconcile_gather_slot(cfg, "g1", now_utc=now).reason == "gather_released_infeasible"

    # 4. Worker role == borrow
    _write_group(cfg, "grp_borrow", scheduling_role="borrow")
    _write_task_and_slot(cfg, task_id="t_borrow", machine_name="g1", group_name="grp_borrow")
    assert reconcile_gather_slot(cfg, "g1", now_utc=now).reason == "gather_released_infeasible"

    # 5. W > gpu_limit_gpus
    _write_group(cfg, "grp_limit", gpu_limit_gpus=2)
    _write_task_and_slot(cfg, task_id="t_limit", machine_name="g1", group_name="grp_limit", requested_gpus=4)
    assert reconcile_gather_slot(cfg, "g1", now_utc=now).reason == "gather_released_infeasible"

    # 6. Valid fresh gpu.json shows len(visible - draining) < W
    _write_target_state(cfg, machine_name="g1", now=now, visible_gpus=[0, 1, 2, 3], draining_gpus=[2, 3])
    _write_task_and_slot(cfg, task_id="t_gpu_drain", machine_name="g1", requested_gpus=4)
    assert reconcile_gather_slot(cfg, "g1", now_utc=now).reason == "gather_released_infeasible"
    assert load_task(cfg, "t_gpu_drain").gather_state is None


def test_transient_heartbeat_corrupt_registration_and_external_vram_preserved(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    base_now = datetime(2026, 12, 14, 7, 0, 0, tzinfo=timezone.utc)

    # 1. Transient heartbeat delay -> preserved!
    _write_target_state(
        cfg,
        machine_name="g1",
        now=base_now,
        heartbeat_delta=timedelta(seconds=-120),
        heartbeat_interval=10.0,
    )
    _write_task_and_slot(cfg, task_id="t_hb", machine_name="g1")
    res_hb = reconcile_gather_slot(cfg, "g1", now_utc=base_now)
    assert res_hb.action == "deferred_uncertain"
    assert res_hb.reason == "heartbeat_stale"
    assert res_hb.mutated is False
    assert read_gather_slot(cfg.shared_root, "g1") is not None
    assert load_task(cfg, "t_hb").gather_state is not None

    # 2. Unreadable / corrupt registration -> NEVER infer retirement!
    reg_path = machine_registration_path(cfg.shared_root, "g1")
    reg_path.write_text("{corrupt-json", encoding="utf-8")
    res_corrupt = reconcile_gather_slot(cfg, "g1", now_utc=base_now)
    assert res_corrupt.action == "deferred_uncertain"
    assert res_corrupt.reason == "registration_unreadable"
    assert res_corrupt.mutated is False
    assert read_gather_slot(cfg.shared_root, "g1") is not None
    assert load_task(cfg, "t_hb").gather_state is not None

    # 3. External VRAM temporary busy -> preserved!
    _write_target_state(
        cfg,
        machine_name="g1",
        now=base_now,
        visible_gpus=[0, 1, 2, 3],
        external_busy_gpus=[0, 1],
    )
    res_ext = reconcile_gather_slot(cfg, "g1", now_utc=base_now)
    assert res_ext.action == "preserved"
    assert res_ext.mutated is False
    assert read_gather_slot(cfg.shared_root, "g1") is not None
    assert load_task(cfg, "t_hb").gather_state is not None


def test_bounded_reconcile_gather_slots_rotates_and_schedules_recheck(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    now = datetime(2026, 12, 14, 7, 0, 0, tzinfo=timezone.utc)
    for idx, machine in enumerate(("g1", "g2", "g3")):
        _write_target_state(cfg, machine_name=machine, now=now, expires_delta=timedelta(seconds=20 + idx * 10))
        _write_task_and_slot(cfg, task_id=f"task_{machine}", machine_name=machine, placement_machines=(machine,))

    step1 = reconcile_gather_slots(cfg, max_slots=2, now_utc=now)
    assert step1.scanned == 2
    assert step1.more is True
    assert step1.next_cursor_machine == "g2"
    assert step1.next_check_at is not None

    step2 = reconcile_gather_slots(cfg, max_slots=2, start_after_machine=step1.next_cursor_machine, now_utc=now)
    assert step2.scanned == 2
    assert [o.machine_name for o in step2.outcomes] == ["g3", "g1"]


def test_gpu_snapshot_registration_generation_mismatch_preserves_gather(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    now = _write_target_state(
        cfg,
        machine_name="g1",
        reg_generation="reg-gen-2",
        agent_reg_generation="reg-gen-2",
        gpu_reg_generation="reg-gen-1",
        visible_gpus=[0, 1, 2, 3],
        draining_gpus=[2, 3],
    )
    _write_task_and_slot(
        cfg,
        task_id="t_gen_mismatch",
        machine_name="g1",
        requested_gpus=4,
        reg_generation="reg-gen-2",
    )
    res = reconcile_gather_slot(cfg, "g1", now_utc=now)
    assert res.action == "preserved"
    assert res.mutated is False
    assert load_task(cfg, "t_gen_mismatch").gather_state is not None
    assert read_gather_slot(cfg.shared_root, "g1") is not None


def test_maintenance_service_rotates_gather_cursor_across_nine_plus_slots(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.runtime.maintenance_service import advance_maintenance_work

    cfg = _make_cfg(tmp_path)
    now = datetime.now(timezone.utc)
    machines = [f"g{idx:02d}" for idx in range(1, 10)]
    for machine in machines[:-1]:
        _write_target_state(cfg, machine_name=machine, now=now, expires_delta=timedelta(hours=1))
        _write_task_and_slot(cfg, task_id=f"task_{machine}", machine_name=machine, placement_machines=(machine,))

    # Only the 9th slot is expired; first slice of 8 will not reach g09.
    _write_target_state(cfg, machine_name="g09", now=now, expires_delta=timedelta(seconds=-10))
    _write_task_and_slot(cfg, task_id="task_g09", machine_name="g09", placement_machines=("g09",))

    first = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
    assert first["maintenance_state"] == "pending"
    assert first["more"] is True
    assert read_gather_slot(cfg.shared_root, "g09") is not None

    second = advance_maintenance_work(cfg, reservation_runtime_root=cfg.runtime_root)
    assert read_gather_slot(cfg.shared_root, "g09") is None
    assert load_task(cfg, "task_g09").gather_state is None
    assert second["maintenance_state"] == "waiting"


def test_gather_retains_matching_overlay_when_dependency_evidence_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qqtools.plugins.qexp.runtime import gather_recovery

    cfg = _make_cfg(tmp_path)
    now = _write_target_state(cfg, machine_name="g1")
    task, slot = _write_task_and_slot(cfg, depends_on=["parent"])
    before = load_task(cfg, task.task_id).to_dict()

    def unreadable(*args):
        raise OSError("temporary read failure")

    monkeypatch.setattr(gather_recovery, "dependency_gate", unreadable)
    result = reconcile_gather_slot(cfg, "g1", now_utc=now)
    assert result.action == "deferred_uncertain"
    assert result.reason == "dependency_gate_unreadable"
    assert not result.mutated
    assert read_gather_slot(cfg.shared_root, "g1") == slot
    assert load_task(cfg, task.task_id).to_dict() == before
