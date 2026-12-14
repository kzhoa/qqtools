"""Integration tests for multi-process Gather lifecycle races and side-effect-free --dry-run."""

from __future__ import annotations

import multiprocessing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.commands.group import change_worker, create_group, group_control
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, read_gather_slot
from qqtools.plugins.qexp.runtime.paths import machine_path, machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import read_project_id
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.task_queue_controls import (
    arm_task_gather,
    pause_tasks,
    set_task_placement,
    ungather_task,
)
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _make_cfg(tmp_path: Path, machine_name: str = "g1") -> RootConfig:
    cfg = init_shared_root(
        (tmp_path / "proj" / ".qexp").resolve(),
        machine_name,
        runtime_root=(tmp_path / "machine" / machine_name).resolve(),
    )
    activate_ranked_queue(cfg)
    return cfg


def _register_machine(cfg: RootConfig, machine_name: str) -> None:
    now = datetime.now(timezone.utc)
    project_id = read_project_id(cfg.shared_root)
    if not machine_path(cfg.shared_root, machine_name).exists():
        init_shared_root(
            cfg.shared_root,
            machine_name,
            runtime_root=cfg.runtime_root.parent / machine_name,
        )
    atomic_replace(
        machine_registration_path(cfg.shared_root, machine_name),
        {
            "registration": {
                "version": 1,
                "project_id": project_id,
                "shared_root": str(cfg.shared_root),
                "machine_name": machine_name,
                "generation": f"gen-{machine_name}",
                "runtime_instance_id": f"rt-{machine_name}",
                "runtime_root": str(cfg.runtime_root),
                "state": "eligible",
                "eligibility_expires_at": (now + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
                "recovery_prepared": True,
            }
        },
    )
    atomic_replace(
        shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json",
        {
            "agent": {
                "machine_name": machine_name,
                "instance_id": f"inst-{machine_name}",
                "pid": 22222,
                "configured_mode": "active",
                "observed_state": "idle",
                "started_at": (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": now.isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": 10.0,
                "registration_generation": f"gen-{machine_name}",
                "writer_capabilities": [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
                "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1, 2, 3]},
            }
        },
    )


def _worker_arm(
    project_root: str, shared_root: str, runtime_root: str, caller: str, task_id: str, target: str, q: Any, barrier: Any
) -> None:
    cfg = RootConfig(
        project_root=Path(project_root),
        shared_root=Path(shared_root),
        runtime_root=Path(runtime_root),
        machine_name=caller,
    )
    barrier.wait(timeout=15)
    res = arm_task_gather(cfg, task_id, target)
    q.put((target, task_id, res))


def _worker_pause(
    project_root: str, shared_root: str, runtime_root: str, caller: str, task_id: str, q: Any, barrier: Any
) -> None:
    cfg = RootConfig(
        project_root=Path(project_root),
        shared_root=Path(shared_root),
        runtime_root=Path(runtime_root),
        machine_name=caller,
    )
    barrier.wait(timeout=15)
    res = pause_tasks(cfg, [task_id])
    q.put(("pause", task_id, res))


def _worker_placement_exclude(
    project_root: str, shared_root: str, runtime_root: str, caller: str, task_id: str, q: Any, barrier: Any
) -> None:
    cfg = RootConfig(
        project_root=Path(project_root),
        shared_root=Path(shared_root),
        runtime_root=Path(runtime_root),
        machine_name=caller,
    )
    barrier.wait(timeout=15)
    res = set_task_placement(cfg, [task_id], mode="machines", machines=["g2"])
    q.put(("placement", task_id, res))


def _worker_group_pause(
    project_root: str, shared_root: str, runtime_root: str, caller: str, group_name: str, q: Any, barrier: Any
) -> None:
    cfg = RootConfig(
        project_root=Path(project_root),
        shared_root=Path(shared_root),
        runtime_root=Path(runtime_root),
        machine_name=caller,
    )
    barrier.wait(timeout=15)
    res = group_control(cfg, group_name, "pause")
    q.put(("group_pause", group_name, res))


def _worker_drain(
    project_root: str,
    shared_root: str,
    runtime_root: str,
    caller: str,
    group_name: str,
    machine: str,
    q: Any,
    barrier: Any,
) -> None:
    cfg = RootConfig(
        project_root=Path(project_root),
        shared_root=Path(shared_root),
        runtime_root=Path(runtime_root),
        machine_name=caller,
    )
    barrier.wait(timeout=15)
    res = change_worker(cfg, group_name, machine, "drain")
    q.put(("drain", machine, res))


def _snapshot_tree(root: Path) -> dict[str, tuple[bool, int]]:
    snap: dict[str, tuple[bool, int]] = {}
    for p in sorted(root.rglob("*")):
        st = p.lstat()
        snap[str(p.relative_to(root))] = (p.is_dir(), st.st_mtime_ns)
    return snap


def test_dry_run_filesystem_inventory_unchanged(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, "g1")
    t1 = submit(cfg, ["echo", "dry"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})

    before_arm = _snapshot_tree(cfg.shared_root)
    res_arm = arm_task_gather(cfg, t1.task_id, "g1", dry_run=True)
    assert res_arm["counts"]["accepted"] == 1
    after_arm = _snapshot_tree(cfg.shared_root)
    assert before_arm == after_arm

    assert arm_task_gather(cfg, t1.task_id, "g1")["counts"]["accepted"] == 1
    before_ungather = _snapshot_tree(cfg.shared_root)
    res_ungather = ungather_task(cfg, t1.task_id, dry_run=True)
    assert res_ungather["counts"]["accepted"] == 1
    after_ungather = _snapshot_tree(cfg.shared_root)
    assert before_ungather == after_ungather


def test_multiprocess_gather_same_task_two_machines_race(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, "g1")
    _register_machine(cfg, "g2")
    t = submit(cfg, ["echo", "race1"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1", "g2"]})

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()
    p1 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g1", t.task_id, "g1", q, barrier),
    )
    p2 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g2", t.task_id, "g2", q, barrier),
    )
    p1.start()
    p2.start()
    p1.join(timeout=20)
    p2.join(timeout=20)
    assert p1.exitcode == 0 and p2.exitcode == 0

    results = [q.get(timeout=5), q.get(timeout=5)]
    accepted_targets = [target for target, _tid, res in results if res["counts"]["accepted"] == 1]
    assert len(accepted_targets) == 1
    winner = accepted_targets[0]
    loser = "g2" if winner == "g1" else "g1"

    final_task = load_task(cfg, t.task_id)
    assert final_task.gather_target == winner
    winner_slot = read_gather_slot(cfg.shared_root, winner)
    assert winner_slot is not None and winner_slot.task_id == t.task_id and winner_slot.state == "active"
    assert read_gather_slot(cfg.shared_root, loser) is None


def test_multiprocess_gather_two_tasks_same_machine_race(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, "g1")
    t1 = submit(cfg, ["echo", "r1"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    t2 = submit(cfg, ["echo", "r2"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})

    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()
    p1 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g1", t1.task_id, "g1", q, barrier),
    )
    p2 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g1", t2.task_id, "g1", q, barrier),
    )
    p1.start()
    p2.start()
    p1.join(timeout=20)
    p2.join(timeout=20)
    assert p1.exitcode == 0 and p2.exitcode == 0

    results = [q.get(timeout=5), q.get(timeout=5)]
    winners = [tid for _target, tid, res in results if res["counts"]["accepted"] == 1]
    assert len(winners) == 1
    winner = winners[0]
    loser = t2.task_id if winner == t1.task_id else t1.task_id

    slot = read_gather_slot(cfg.shared_root, "g1")
    assert slot is not None and slot.task_id == winner and slot.state == "active"
    assert load_task(cfg, winner).gather_target == "g1"
    assert load_task(cfg, loser).gather_state is None


def test_multiprocess_gather_vs_pause_and_placement_races(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, "g1")
    _register_machine(cfg, "g2")

    # Race 1: gather(T1, g1) vs pause(T1)
    t1 = submit(cfg, ["echo", "rp"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1", "g2"]})
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()
    p1 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g1", t1.task_id, "g1", q, barrier),
    )
    p2 = ctx.Process(
        target=_worker_pause,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g2", t1.task_id, q, barrier),
    )
    p1.start()
    p2.start()
    p1.join(timeout=20)
    p2.join(timeout=20)
    assert p1.exitcode == 0 and p2.exitcode == 0

    final_t1 = load_task(cfg, t1.task_id)
    assert final_t1.is_paused
    assert final_t1.gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None

    # Race 2: gather(T2, g1) vs placement set(T2, machines=["g2"])
    t2 = submit(cfg, ["echo", "rpl"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1", "g2"]})
    barrier2 = ctx.Barrier(2)
    q2 = ctx.Queue()
    p3 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g1", t2.task_id, "g1", q2, barrier2),
    )
    p4 = ctx.Process(
        target=_worker_placement_exclude,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g2", t2.task_id, q2, barrier2),
    )
    p3.start()
    p4.start()
    p3.join(timeout=20)
    p4.join(timeout=20)
    assert p3.exitcode == 0 and p4.exitcode == 0

    final_t2 = load_task(cfg, t2.task_id)
    assert final_t2.placement == {"mode": "machines", "machines": ["g2"]}
    assert final_t2.gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None


def test_multiprocess_gather_vs_group_pause_and_worker_drain_races(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, "g1")
    _register_machine(cfg, "g1")
    _register_machine(cfg, "g2")
    create_group(cfg, "grp", workers=["g1", "g2"])

    t1 = submit(cfg, ["echo", "gp"], requested_gpus=2, group="grp")
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()
    p1 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g1", t1.task_id, "g1", q, barrier),
    )
    p2 = ctx.Process(
        target=_worker_group_pause,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g2", "grp", q, barrier),
    )
    p1.start()
    p2.start()
    p1.join(timeout=20)
    p2.join(timeout=20)
    assert p1.exitcode == 0 and p2.exitcode == 0
    assert load_task(cfg, t1.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None

    group_control(cfg, "grp", "resume")

    t2 = submit(cfg, ["echo", "gd"], requested_gpus=2, group="grp")
    barrier2 = ctx.Barrier(2)
    q2 = ctx.Queue()
    p3 = ctx.Process(
        target=_worker_arm,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g1", t2.task_id, "g1", q2, barrier2),
    )
    p4 = ctx.Process(
        target=_worker_drain,
        args=(str(cfg.project_root), str(cfg.shared_root), str(cfg.runtime_root), "g2", "grp", "g1", q2, barrier2),
    )
    p3.start()
    p4.start()
    p3.join(timeout=20)
    p4.join(timeout=20)
    assert p3.exitcode == 0 and p4.exitcode == 0
    assert load_task(cfg, t2.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None
