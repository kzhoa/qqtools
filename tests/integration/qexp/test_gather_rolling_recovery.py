"""Integration tests for Wave 2 L1 Gather rolling recovery via MaintenanceService & ProjectIO."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io import fence as project_io_fence_module
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.handlers import maintenance_ops as project_io_maintenance_ops
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.gather import (
    GATHER_WRITER_CAPABILITY,
    GatherSlotRecord,
    allocate_gather_generation,
    new_gather_id,
    read_gather_slot,
    unlink_gather_slot_if_matches,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.locks import gather_slot_lock
from qqtools.plugins.qexp.runtime.maintenance_service import advance_maintenance_work
from qqtools.plugins.qexp.runtime.paths import machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.scheduling_mutations import (
    GatherOverlay,
    build_placement,
    build_scheduling,
    update_task_placement,
)
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _setup_peer_runtime(tmp_path: Path, peer_name: str = "g2") -> tuple[MachineRuntime, RootConfig, Any, int]:
    runtime = MachineRuntime(tmp_path / "machine" / peer_name)
    initialize_machine(runtime, peer_name)
    cfg = init_shared_root(
        (tmp_path / "project" / ".qexp").resolve(),
        peer_name,
    )
    activate_ranked_queue(cfg)
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, _bindings = runtime.load_registry()
    return runtime, cfg, binding, revision


def _write_machine_files(
    cfg: RootConfig,
    *,
    machine_name: str,
    now: datetime,
    reg_state: str = "eligible",
    reg_generation: str = "reg-gen-1",
    expires_delta: timedelta = timedelta(hours=1),
    visible_gpus: list[int] | None = None,
) -> None:
    project_id = read_project_id(cfg.shared_root)
    reg_payload: dict[str, Any] = {
        "registration": {
            "version": 1,
            "project_id": project_id,
            "shared_root": str(cfg.shared_root),
            "machine_name": machine_name,
            "generation": reg_generation,
            "runtime_instance_id": f"rt-{machine_name}",
            "runtime_root": str(cfg.shared_root.parent / f"rt-{machine_name}"),
            "state": reg_state,
            "eligibility_expires_at": (now + expires_delta).isoformat().replace("+00:00", "Z"),
            "recovery_prepared": True,
        }
    }
    if reg_state == "retired":
        reg_payload["registration"].update(
            {
                "retired_generation": reg_generation,
                "retired_at": now.isoformat().replace("+00:00", "Z"),
                "retired_by_machine": cfg.machine_name,
                "retired_reason": "offline_retired",
            }
        )
    atomic_replace(machine_registration_path(cfg.shared_root, machine_name), reg_payload)

    vis = [0, 1, 2, 3] if visible_gpus is None else visible_gpus
    gpu_policy = {
        "visible_status": "available" if vis else "empty",
        "visible_gpu_ids": vis,
        "draining_gpu_ids": [],
    }
    state_dir = shared_paths(cfg.shared_root)["machines"] / machine_name / "state"
    atomic_replace(
        state_dir / "agent.json",
        {
            "agent": {
                "machine_name": machine_name,
                "instance_id": f"inst-{machine_name}",
                "pid": 22222,
                "configured_mode": "active",
                "observed_state": "idle",
                "started_at": (now - timedelta(minutes=10)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": now.isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": 10.0,
                "registration_generation": reg_generation,
                "writer_capabilities": [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
                "gpu_policy": gpu_policy,
            }
        },
    )
    atomic_replace(
        state_dir / "gpu.json",
        {
            "gpu": {
                "observed_at": now.isoformat().replace("+00:00", "Z"),
                "visible_gpus": vis,
                "draining_gpus": [],
                "capacity_known": True,
                "gpu_policy": gpu_policy,
            }
        },
    )


def _create_gathered_task(
    cfg: RootConfig,
    *,
    task_id: str,
    target_machine: str,
    slot_state: str = "active",
    attach_overlay: bool = True,
    placement_machines: tuple[str, ...] = ("g1", "g2"),
) -> tuple[TaskRecord, GatherSlotRecord]:
    with gather_slot_lock(cfg.shared_root, target_machine):
        generation = allocate_gather_generation(cfg.shared_root, target_machine)
    gather_id = new_gather_id()
    overlay = GatherOverlay(gather_id=gather_id, target_machine=target_machine, generation=generation)
    task = TaskRecord.new_ranked(
        task_id=task_id,
        machine=cfg.machine_name,
        spec=TaskSpec(
            command=["python", "-c", "pass"],
            working_directory=str(cfg.shared_root.parent),
            lane="gpu",
            requested_gpus=4,
        ),
        queue_rank=1000,
        group_name=None,
        placement_mode="machines",
        placement_machines=list(placement_machines),
        gather=overlay.to_dict() if attach_overlay else None,
        name=task_id,
    )
    save_task(cfg, task)
    ReadyIndex(cfg).rebuild()

    slot = GatherSlotRecord(
        schema_version=1,
        state=slot_state,  # type: ignore[arg-type]
        project_id=read_project_id(cfg.shared_root),
        machine_name=target_machine,
        registration_generation="reg-gen-1",
        task_id=task_id,
        group_name=None,
        requested_gpus=4,
        gather_id=gather_id,
        generation=generation,
        created_at="2026-12-14T06:00:00Z",
        created_by_machine=cfg.machine_name,
    )
    write_gather_slot(cfg.shared_root, slot)
    return task, slot


def _run_maintenance_ops_step(runtime: MachineRuntime, binding: Any, revision: int) -> dict[str, Any]:
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    try:
        request = executor.prepare_maintenance_descriptor_advance(binding, revision)
        fence = project_io_fence_module.MutationFence(request, runtime.root, executor.paths)
        return project_io_maintenance_ops._maintenance_descriptor_advance(
            request,
            runtime.root,
            executor.paths,
            fence,
        )
    finally:
        executor.shutdown()


def test_maintenance_ops_recovers_crashed_arming_slot(tmp_path: Path) -> None:
    runtime, cfg, binding, revision = _setup_peer_runtime(tmp_path, "g2")
    now = datetime.now(timezone.utc)
    _write_machine_files(cfg, machine_name="g1", now=now)

    # (a1) Crashed arming WITHOUT matching Task overlay -> unlinked.
    _create_gathered_task(
        cfg,
        task_id="task_abandoned_arm",
        target_machine="g1",
        slot_state="arming",
        attach_overlay=False,
    )
    evidence = _run_maintenance_ops_step(runtime, binding, revision)
    assert evidence["maintenance_state"] == "idle"
    assert read_gather_slot(cfg.shared_root, "g1") is None

    # (a2) Crashed arming WITH matching Task overlay -> finalized to active + schedules recheck.
    _task, slot = _create_gathered_task(
        cfg,
        task_id="task_matching_arm",
        target_machine="g1",
        slot_state="arming",
        attach_overlay=True,
    )
    evidence2 = _run_maintenance_ops_step(runtime, binding, revision)
    assert evidence2["maintenance_state"] == "waiting"
    assert evidence2["idle_blocking"] is False
    assert evidence2["next_due_at"] is not None
    reloaded = read_gather_slot(cfg.shared_root, "g1")
    assert reloaded is not None
    assert reloaded.state == "active"
    assert reloaded.gather_id == slot.gather_id


def test_maintenance_ops_recovers_old_cli_placement_retarget(tmp_path: Path) -> None:
    runtime, cfg, binding, revision = _setup_peer_runtime(tmp_path, "g2")
    now = datetime.now(timezone.utc)
    _write_machine_files(cfg, machine_name="g1", now=now)

    task, _slot = _create_gathered_task(
        cfg,
        task_id="task_retargeted",
        target_machine="g1",
        slot_state="active",
        attach_overlay=True,
        placement_machines=("g1", "g2"),
    )

    # Simulate an old-CLI placement retarget to ("g2",) that left T.scheduling.gather + gathers/g1.json intact.
    update_task_placement(task, {"mode": "machines", "machines": ["g2"]})
    task.meta["revision"] += 1
    save_task(cfg, task)

    evidence = _run_maintenance_ops_step(runtime, binding, revision)
    assert evidence["maintenance_state"] == "idle"
    assert read_gather_slot(cfg.shared_root, "g1") is None
    reloaded = load_task(cfg, "task_retargeted")
    assert reloaded.gather_state is None
    assert reloaded.placement == {"mode": "machines", "machines": ["g2"]}


def test_maintenance_recovers_expired_and_retired_offline_target_with_zero_free_gpus(tmp_path: Path) -> None:
    runtime, cfg, binding, revision = _setup_peer_runtime(tmp_path, "g2")
    now = datetime.now(timezone.utc)

    # Target g1 has 0 visible GPUs and expired registration while offline; peer g2 runs maintenance.
    _write_machine_files(
        cfg,
        machine_name="g1",
        now=now,
        reg_state="eligible",
        expires_delta=timedelta(seconds=-30),
        visible_gpus=[],
    )

    _create_gathered_task(
        cfg,
        task_id="task_expired_target",
        target_machine="g1",
        slot_state="active",
        attach_overlay=True,
    )
    evidence = _run_maintenance_ops_step(runtime, binding, revision)
    assert evidence["maintenance_state"] == "idle"
    assert read_gather_slot(cfg.shared_root, "g1") is None
    assert load_task(cfg, "task_expired_target").gather_state is None

    # Now test confirmed retirement via advance_maintenance_work while target is offline.
    _write_machine_files(cfg, machine_name="g1", now=now, reg_state="retired", visible_gpus=[])
    _create_gathered_task(
        cfg,
        task_id="task_retired_target",
        target_machine="g1",
        slot_state="active",
        attach_overlay=True,
    )
    progress = advance_maintenance_work(cfg, reservation_runtime_root=runtime.root, max_scan=1)
    assert progress["maintenance_state"] == "idle"
    assert read_gather_slot(cfg.shared_root, "g1") is None
    assert load_task(cfg, "task_retired_target").gather_state is None


def test_delayed_recovery_cannot_unlink_newer_gather_generation(tmp_path: Path) -> None:
    runtime, cfg, binding, revision = _setup_peer_runtime(tmp_path, "g2")
    now = datetime.now(timezone.utc)
    _write_machine_files(cfg, machine_name="g1", now=now)

    # Arm A
    task_a, slot_a = _create_gathered_task(
        cfg,
        task_id="task_aba_integ",
        target_machine="g1",
        slot_state="active",
        attach_overlay=True,
    )
    # Release A on Task + Arm B on the same (Task, Machine) with generation > A.generation
    with gather_slot_lock(cfg.shared_root, "g1"):
        gen_b = allocate_gather_generation(cfg.shared_root, "g1")
    id_b = new_gather_id()
    assert gen_b > slot_a.generation
    task_a.scheduling = build_scheduling(
        1000,
        gather=GatherOverlay(gather_id=id_b, target_machine="g1", generation=gen_b),
    )
    task_a.meta["revision"] += 1
    task_a.ready_generation += 1
    save_task(cfg, task_a)
    ReadyIndex(cfg).rebuild()

    slot_b = GatherSlotRecord(
        schema_version=1,
        state="active",
        project_id=slot_a.project_id,
        machine_name="g1",
        registration_generation="reg-gen-1",
        task_id="task_aba_integ",
        group_name=None,
        requested_gpus=4,
        gather_id=id_b,
        generation=gen_b,
        created_at="2026-12-14T06:05:00Z",
        created_by_machine="g2",
    )
    write_gather_slot(cfg.shared_root, slot_b)

    # Delayed cleanup for A must NOT unlink B!
    assert (
        unlink_gather_slot_if_matches(
            cfg.shared_root,
            "g1",
            gather_id=slot_a.gather_id,
            generation=slot_a.generation,
            task_id=slot_a.task_id,
        )
        is False
    )

    # Maintenance step also preserves B intact.
    evidence = _run_maintenance_ops_step(runtime, binding, revision)
    assert evidence["maintenance_state"] == "waiting"
    current_slot = read_gather_slot(cfg.shared_root, "g1")
    assert current_slot is not None
    assert current_slot.gather_id == id_b
    assert current_slot.generation == gen_b
    current_task = load_task(cfg, "task_aba_integ")
    assert current_task.gather_state == {"gather_id": id_b, "target_machine": "g1", "generation": gen_b}
