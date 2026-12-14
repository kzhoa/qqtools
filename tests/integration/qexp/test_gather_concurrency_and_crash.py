"""Wave 5 Card V1: Multi-process Gather concurrency races and real-disk crash recovery tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_claim_op
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIOEpoch,
    ProjectIORequest,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.gather import (
    GATHER_WRITER_CAPABILITY,
    GatherSlotRecord,
    read_gather_slot,
    unlink_gather_slot_if_matches,
)
from qqtools.plugins.qexp.runtime.gather_recovery import reconcile_gather_slot
from qqtools.plugins.qexp.runtime.paths import machine_registration_path, shared_paths
from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task
from qqtools.plugins.qexp.runtime.records import TaskRecord, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from tests.integration.qexp.kernel_test_support import FileEventBarrier, run_with_crash_injection

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]

_PROJECT_SRC = str(Path(__file__).resolve().parents[3] / "src")
_TESTS_ROOT = str(Path(__file__).resolve().parents[3])


def _setup_cluster(
    tmp_path: Path, *, machines: tuple[str, ...] = ("g1", "g2")
) -> tuple[dict[str, RootConfig], dict[str, MachineRuntime], str, dict[str, str]]:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    cfgs: dict[str, RootConfig] = {}
    runtimes: dict[str, MachineRuntime] = {}
    reg_gens: dict[str, str] = {}
    now = datetime.now(timezone.utc)

    m0 = machines[0]
    rt0 = MachineRuntime(tmp_path.resolve() / f"runtime_{m0}")
    initialize_machine(rt0, m0)
    cfg0 = init_shared_root(shared, m0, runtime_root=rt0.root)
    activate_ranked_queue(cfg0)
    b0 = rt0.add_binding(shared, m0)
    project_id = b0.project_id

    for idx, machine in enumerate(machines):
        if idx == 0:
            rt = rt0
            reg_gen = b0.generation
        else:
            rt = MachineRuntime(tmp_path.resolve() / f"runtime_{machine}")
            initialize_machine(rt, machine)
            init_shared_root(shared, machine, runtime_root=rt.root)
            b = rt.add_binding(shared, machine)
            reg_gen = b.generation
        proj_paths = rt.project_paths(project_id)
        cfg = RootConfig.from_canonical_paths(shared, proj, machine, proj_paths["root"])

        atomic_replace(
            machine_registration_path(shared, machine),
            {
                "registration": {
                    "version": 1,
                    "project_id": project_id,
                    "shared_root": str(shared),
                    "machine_name": machine,
                    "generation": reg_gen,
                    "runtime_instance_id": rt.instance_id,
                    "runtime_root": str(rt.root),
                    "state": "eligible",
                    "eligibility_expires_at": (now + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
                    "recovery_prepared": True,
                }
            },
        )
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
            instance_id=rt.instance_id,
            pid=3000 + idx,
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
        # Ensure agent.json advertises gather-v1 and matching registration_generation.
        agent_path = shared_paths(shared)["machines"] / machine / "state" / "agent.json"
        atomic_replace(
            agent_path,
            {
                "agent": {
                    "machine_name": machine,
                    "instance_id": rt.instance_id,
                    "pid": 3000 + idx,
                    "configured_mode": "active",
                    "observed_state": "idle",
                    "started_at": utc_now(),
                    "heartbeat_at": utc_now(),
                    "heartbeat_interval_seconds": 10.0,
                    "registration_generation": reg_gen,
                    "writer_capabilities": ["ranked-queue-v1", GATHER_WRITER_CAPABILITY],
                    "gpu_policy": {"visible_status": "available", "visible_gpu_ids": [0, 1, 2, 3]},
                }
            },
        )
        cfgs[machine] = cfg
        runtimes[machine] = rt
        reg_gens[machine] = reg_gen

    return cfgs, runtimes, project_id, reg_gens


def _make_claim_payload(
    cfg: RootConfig,
    rt: MachineRuntime,
    task: TaskRecord,
    *,
    project_id: str,
    reg_gen: str,
    gpu_ids: tuple[int, ...],
    kind: str,
    gather_slot: GatherSlotRecord | None = None,
) -> dict[str, Any]:
    request_id = uuid.uuid4().hex
    attempt_num = int(task.attempt_control["next_attempt_number"])
    attempt_id = f"{task.task_id}-attempt-{attempt_num}"
    token = int(task.claim_control["fencing_epoch"]) + 1
    res_id = uuid.uuid4().hex[:16]
    acq_id = uuid.uuid4().hex[:16]
    epoch = "c" * 32
    atomic_replace(
        rt.paths["project_io_epoch"],
        ProjectIOEpoch(
            protocol_version=PROJECT_IO_PROTOCOL_VERSION,
            runtime_id=rt.instance_id,
            executor_epoch=epoch,
            active=True,
            completion_sequence=0,
            created_at=utc_now(),
        ).to_dict(),
    )
    offer = {
        "offer_id": res_id,
        "acquisition_id": acq_id,
        "reservation_id": res_id,
        "executor_epoch": epoch,
        "request_id": request_id,
        "project_id": project_id,
        "shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_num,
        "fencing_token": token,
        "lane": "gpu",
        "gpu_ids": list(gpu_ids),
        "cpu_slots": 0,
        "group_name": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admitted_as_borrow": False,
    }
    candidate: dict[str, Any] = {
        "scheduling_model": "ranked_queue_v1",
        "kind": kind,
        "task_id": task.task_id,
        "task_revision": int(task.meta["revision"]),
        "ready_generation": int(task.ready_generation),
        "queue_rank": int(task.queue_rank or 0),
        "lane": "gpu",
        "admission_role": "primary",
        "requested_gpus": int(task.spec.requested_gpus or 0),
        "requested_cpus": 0,
        "group_name": None,
        "attempt_number": attempt_num,
        "attempt_id": attempt_id,
        "fencing_token": token,
    }
    if kind == "ready_v3_bucket_entry":
        candidate["bucket_key"] = bucket_address_for_task(task).bucket_key
        candidate["bucket_revision"] = 0
    elif kind == "active_gather_target":
        assert gather_slot is not None
        candidate["gather_id"] = gather_slot.gather_id
        candidate["gather_generation"] = gather_slot.generation

    return {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": rt.instance_id,
        "executor_epoch": epoch,
        "request_id": request_id,
        "operation_kind": "scheduler_claim",
        "project_id": project_id,
        "canonical_shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "registry_revision": 1,
        "source_revisions": {"ready_v3_index": 0},
        "provisional_offer_id": res_id,
        "prepared_at": utc_now(),
        "parameters": {
            "machine_name": cfg.machine_name,
            "lane": "gpu",
            "admission_role": "primary",
            "candidate": candidate,
            "offer": offer,
        },
    }


def _spawn_barrier_race(tmp_path: Path, specs: list[tuple[str, str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    go_path = tmp_path / f"go_{uuid.uuid4().hex[:8]}.json"
    procs: list[tuple[str, subprocess.Popen[str], Path]] = []
    for name, script, payload in specs:
        ready_p = tmp_path / f"{name}_ready_{uuid.uuid4().hex[:8]}.json"
        out_p = tmp_path / f"{name}_out_{uuid.uuid4().hex[:8]}.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{_PROJECT_SRC}{os.pathsep}{_TESTS_ROOT}"
        env["RACE_PAYLOAD"] = json.dumps(
            {**payload, "ready_path": str(ready_p), "go_path": str(go_path), "out_path": str(out_p)}
        )
        proc = subprocess.Popen([sys.executable, "-c", script], env=env, text=True, stderr=subprocess.PIPE)
        FileEventBarrier(ready_p).wait(timeout=15.0)
        procs.append((name, proc, out_p))

    FileEventBarrier(go_path).signal({"go": True})
    results: dict[str, dict[str, Any]] = {}
    for name, proc, out_p in procs:
        _, stderr = proc.communicate(timeout=20.0)
        assert proc.returncode == 0, f"{name} failed: {stderr}"
        results[name] = json.loads(out_p.read_text(encoding="utf-8"))
    return results


_GATHER_RACE_SCRIPT = """
import json, os
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather
from tests.integration.qexp.kernel_test_support import FileEventBarrier

p = json.loads(os.environ["RACE_PAYLOAD"])
FileEventBarrier(Path(p["ready_path"])).signal({"ready": True})
FileEventBarrier(Path(p["go_path"])).wait(timeout=15.0)
cfg = RootConfig.from_canonical_paths(Path(p["shared_root"]), Path(p["project_root"]), p["caller"], Path(p["runtime_root"]))
res = arm_task_gather(cfg, p["task_id"], p["target"])
Path(p["out_path"]).write_text(json.dumps(res), encoding="utf-8")
"""

_UNGATHER_RACE_SCRIPT = """
import json, os
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.task_queue_controls import ungather_task
from tests.integration.qexp.kernel_test_support import FileEventBarrier

p = json.loads(os.environ["RACE_PAYLOAD"])
FileEventBarrier(Path(p["ready_path"])).signal({"ready": True})
FileEventBarrier(Path(p["go_path"])).wait(timeout=15.0)
cfg = RootConfig.from_canonical_paths(Path(p["shared_root"]), Path(p["project_root"]), p["caller"], Path(p["runtime_root"]))
res = ungather_task(cfg, p["task_id"])
Path(p["out_path"]).write_text(json.dumps(res), encoding="utf-8")
"""

_CLAIM_RACE_SCRIPT = """
import json, os
from pathlib import Path
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_claim_op
from qqtools.plugins.qexp.agent.project_io.protocol.records import ProjectIORequest
from tests.integration.qexp.kernel_test_support import FileEventBarrier

p = json.loads(os.environ["RACE_PAYLOAD"])
rt = MachineRuntime(Path(p["runtime_root"]))
req = ProjectIORequest.from_dict({"project_io_request": p["request"]})
FileEventBarrier(Path(p["ready_path"])).signal({"ready": True})
FileEventBarrier(Path(p["go_path"])).wait(timeout=15.0)
ev = _scheduler_claim_op(req, rt.root, rt.paths, MutationFence(request=req, runtime_root=rt.root, paths=rt.paths))
Path(p["out_path"]).write_text(json.dumps(ev), encoding="utf-8")
"""


def test_multiprocess_gather_matrix_d_races_and_aba_safety(tmp_path: Path) -> None:
    """Exercise Matrix D multi-process races with real filesystem locks and ABA safety."""
    cfgs, runtimes, project_id, reg_gens = _setup_cluster(tmp_path, machines=("g1", "g2"))
    g1, g2 = cfgs["g1"], cfgs["g2"]
    rt1, rt2 = runtimes["g1"], runtimes["g2"]

    # 1. gather(T, g1) vs gather(T, g2): at most one binding succeeds.
    t_a = submit(g1, ["echo", "t-a"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1", "g2"]})
    res_1 = _spawn_barrier_race(
        tmp_path,
        [
            (
                "gather_g1",
                _GATHER_RACE_SCRIPT,
                {
                    "shared_root": str(g1.shared_root),
                    "project_root": str(g1.project_root),
                    "runtime_root": str(g1.runtime_root),
                    "caller": "g1",
                    "task_id": t_a.task_id,
                    "target": "g1",
                },
            ),
            (
                "gather_g2",
                _GATHER_RACE_SCRIPT,
                {
                    "shared_root": str(g2.shared_root),
                    "project_root": str(g2.project_root),
                    "runtime_root": str(g2.runtime_root),
                    "caller": "g2",
                    "task_id": t_a.task_id,
                    "target": "g2",
                },
            ),
        ],
    )
    accepted_1 = [name for name, r in res_1.items() if len(r["accepted"]) == 1]
    assert len(accepted_1) == 1
    winner_m = "g1" if accepted_1[0] == "gather_g1" else "g2"
    loser_m = "g2" if winner_m == "g1" else "g1"
    assert load_task(g1, t_a.task_id).gather_target == winner_m
    assert read_gather_slot(g1.shared_root, winner_m) is not None
    assert read_gather_slot(g1.shared_root, loser_m) is None

    # Clean up g1/g2 slot for next race.
    from qqtools.plugins.qexp.runtime.task_queue_controls import ungather_task

    ungather_task(g1, t_a.task_id)

    # 2. gather(T1, g1) vs gather(T2, g1): at most one slot occupant on g1.
    t_b1 = submit(g1, ["echo", "t-b1"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]})
    t_b2 = submit(g1, ["echo", "t-b2"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]})
    res_2 = _spawn_barrier_race(
        tmp_path,
        [
            (
                "gather_b1",
                _GATHER_RACE_SCRIPT,
                {
                    "shared_root": str(g1.shared_root),
                    "project_root": str(g1.project_root),
                    "runtime_root": str(g1.runtime_root),
                    "caller": "g1",
                    "task_id": t_b1.task_id,
                    "target": "g1",
                },
            ),
            (
                "gather_b2",
                _GATHER_RACE_SCRIPT,
                {
                    "shared_root": str(g1.shared_root),
                    "project_root": str(g1.project_root),
                    "runtime_root": str(g1.runtime_root),
                    "caller": "g2",
                    "task_id": t_b2.task_id,
                    "target": "g1",
                },
            ),
        ],
    )
    winners_2 = [name for name, r in res_2.items() if len(r["accepted"]) == 1]
    assert len(winners_2) == 1
    win_tid = t_b1.task_id if winners_2[0] == "gather_b1" else t_b2.task_id
    lose_res = res_2["gather_b2"] if winners_2[0] == "gather_b1" else res_2["gather_b1"]
    assert lose_res["failed"][0]["reason"] == "machine_already_gathered"
    assert read_gather_slot(g1.shared_root, "g1").task_id == win_tid
    ungather_task(g1, win_tid)

    # 3. gather(T, g1) vs claim(T, g2) & claim(S, g1)
    t_c = submit(g1, ["echo", "t-c"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1", "g2"]})
    s_c = submit(g1, ["echo", "s-c"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    req_t_g2 = _make_claim_payload(
        g2,
        rt2,
        load_task(g1, t_c.task_id),
        project_id=project_id,
        reg_gen=reg_gens["g2"],
        gpu_ids=(0, 1, 2),
        kind="ready_v3_bucket_entry",
    )
    req_s_g1 = _make_claim_payload(
        g1,
        rt1,
        load_task(g1, s_c.task_id),
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1),
        kind="ready_v3_bucket_entry",
    )
    res_3 = _spawn_barrier_race(
        tmp_path,
        [
            (
                "gather_tc",
                _GATHER_RACE_SCRIPT,
                {
                    "shared_root": str(g1.shared_root),
                    "project_root": str(g1.project_root),
                    "runtime_root": str(g1.runtime_root),
                    "caller": "g1",
                    "task_id": t_c.task_id,
                    "target": "g1",
                },
            ),
            ("claim_tc_g2", _CLAIM_RACE_SCRIPT, {"runtime_root": str(rt2.root), "request": req_t_g2}),
            ("claim_sc_g1", _CLAIM_RACE_SCRIPT, {"runtime_root": str(rt1.root), "request": req_s_g1}),
        ],
    )
    if len(res_3["gather_tc"]["accepted"]) == 1:
        assert res_3["claim_tc_g2"]["outcome"] == "no_claim"
        if res_3["claim_sc_g1"]["outcome"] == "no_claim":
            assert res_3["claim_sc_g1"]["reason"] == "held_by_gather"
        ungather_task(g1, t_c.task_id)
    else:
        assert res_3["claim_tc_g2"]["outcome"] == "claimed"
        assert load_task(g1, t_c.task_id).state["projection"] == "running"
        assert read_gather_slot(g1.shared_root, "g1") is None

    # 4. ungather(T) vs claim(T, g1) with active_gather_target
    t_d = submit(g1, ["echo", "t-d"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]})
    arm_res = arm_task_gather(g1, t_d.task_id, "g1")
    assert len(arm_res["accepted"]) == 1
    slot_d = read_gather_slot(g1.shared_root, "g1")
    assert slot_d is not None
    req_td_g1 = _make_claim_payload(
        g1,
        rt1,
        load_task(g1, t_d.task_id),
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1, 2),
        kind="active_gather_target",
        gather_slot=slot_d,
    )
    res_4 = _spawn_barrier_race(
        tmp_path,
        [
            (
                "ungather_td",
                _UNGATHER_RACE_SCRIPT,
                {
                    "shared_root": str(g1.shared_root),
                    "project_root": str(g1.project_root),
                    "runtime_root": str(g1.runtime_root),
                    "caller": "g1",
                    "task_id": t_d.task_id,
                },
            ),
            ("claim_td_g1", _CLAIM_RACE_SCRIPT, {"runtime_root": str(rt1.root), "request": req_td_g1}),
        ],
    )
    if res_4["claim_td_g1"]["outcome"] == "claimed":
        assert load_task(g1, t_d.task_id).state["projection"] == "running"
        assert load_task(g1, t_d.task_id).gather_state is None
        assert read_gather_slot(g1.shared_root, "g1") is None
    else:
        assert len(res_4["ungather_td"]["accepted"]) == 1
        assert res_4["claim_td_g1"]["outcome"] == "no_claim"
        assert load_task(g1, t_d.task_id).state["projection"] == "queued"
        assert load_task(g1, t_d.task_id).gather_state is None
        assert read_gather_slot(g1.shared_root, "g1") is None

    # 5. Delayed old cleanup vs re-armed new generation (ABA safety)
    t_aba = submit(g1, ["echo", "t-aba"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]})
    arm_old = arm_task_gather(g1, t_aba.task_id, "g1")
    old_gid = arm_old["accepted"][0]["gather_id"]
    old_gen = arm_old["accepted"][0]["generation"]
    ungather_task(g1, t_aba.task_id)

    arm_new = arm_task_gather(g1, t_aba.task_id, "g1")
    new_gid = arm_new["accepted"][0]["gather_id"]
    new_gen = arm_new["accepted"][0]["generation"]
    assert new_gen > old_gen
    assert new_gid != old_gid

    # Delayed conditional unlink using old (gather_id, generation) must be a no-op!
    assert (
        unlink_gather_slot_if_matches(
            g1.shared_root, "g1", gather_id=old_gid, generation=old_gen, task_id=t_aba.task_id
        )
        is False
    )
    current_slot = read_gather_slot(g1.shared_root, "g1")
    assert current_slot is not None
    assert current_slot.gather_id == new_gid
    assert current_slot.generation == new_gen


def test_crash_recovery_matrix_arming_active_and_claim_unlink(tmp_path: Path) -> None:
    """Exercise Matrix E real-disk crash injection and fresh-process recovery convergence."""
    cfgs, runtimes, project_id, reg_gens = _setup_cluster(tmp_path, machines=("g1", "g2"))
    g1 = cfgs["g1"]
    rt1 = runtimes["g1"]

    # 1. Crash after `arming` lookup write, before Task Gather commit -> fresh reconciliation unlinks abandoned arming.
    t1 = submit(g1, ["echo", "crash-arming"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]})
    crash_arming_script = """
import json, os
from pathlib import Path
import qqtools.plugins.qexp.runtime.task_queue_controls as tqc
from qqtools.plugins.qexp.config_types import RootConfig
from tests.integration.qexp.kernel_test_support import maybe_crash_at

p = json.loads(os.environ["CRASH_PAYLOAD"])
cfg = RootConfig.from_canonical_paths(Path(p["shared_root"]), Path(p["project_root"]), "g1", Path(p["runtime_root"]))
orig_write = tqc.write_gather_slot

def crash_after_arming(shared_root, record, **kwargs):
    orig_write(shared_root, record, **kwargs)
    if record.state == "arming":
        maybe_crash_at("after_arming_lookup", mode="exit", exit_code=81)

tqc.write_gather_slot = crash_after_arming
tqc.arm_task_gather(cfg, p["task_id"], "g1")
"""
    hit_1 = tmp_path / "hit_arming.json"
    proc_1 = run_with_crash_injection(
        [sys.executable, "-c", crash_arming_script],
        target_point="after_arming_lookup",
        hit_marker_path=hit_1,
        env={
            "PYTHONPATH": f"{_PROJECT_SRC}{os.pathsep}{_TESTS_ROOT}",
            "CRASH_PAYLOAD": json.dumps(
                {
                    "shared_root": str(g1.shared_root),
                    "project_root": str(g1.project_root),
                    "runtime_root": str(g1.runtime_root),
                    "task_id": t1.task_id,
                }
            ),
        },
    )
    assert proc_1.returncode == 81
    assert hit_1.exists()
    slot_1 = read_gather_slot(g1.shared_root, "g1")
    assert slot_1 is not None and slot_1.state == "arming"
    assert load_task(g1, t1.task_id).gather_state is None

    rec_1 = reconcile_gather_slot(g1, "g1")
    assert rec_1.mutated is True
    assert read_gather_slot(g1.shared_root, "g1") is None
    assert load_task(g1, t1.task_id).gather_state is None

    # 2. Crash after Task Gather commit, before `arming` -> `active` flip -> fresh reconciliation promotes to `active`.
    crash_active_script = """
import json, os
from pathlib import Path
import qqtools.plugins.qexp.runtime.task_queue_controls as tqc
from qqtools.plugins.qexp.config_types import RootConfig
from tests.integration.qexp.kernel_test_support import maybe_crash_at

p = json.loads(os.environ["CRASH_PAYLOAD"])
cfg = RootConfig.from_canonical_paths(Path(p["shared_root"]), Path(p["project_root"]), "g1", Path(p["runtime_root"]))
orig_write = tqc.write_gather_slot

def crash_before_active(shared_root, record, **kwargs):
    if record.state == "active":
        maybe_crash_at("before_active_flip", mode="exit", exit_code=82)
    orig_write(shared_root, record, **kwargs)

tqc.write_gather_slot = crash_before_active
tqc.arm_task_gather(cfg, p["task_id"], "g1")
"""
    hit_2 = tmp_path / "hit_active.json"
    proc_2 = run_with_crash_injection(
        [sys.executable, "-c", crash_active_script],
        target_point="before_active_flip",
        hit_marker_path=hit_2,
        env={
            "PYTHONPATH": f"{_PROJECT_SRC}{os.pathsep}{_TESTS_ROOT}",
            "CRASH_PAYLOAD": json.dumps(
                {
                    "shared_root": str(g1.shared_root),
                    "project_root": str(g1.project_root),
                    "runtime_root": str(g1.runtime_root),
                    "task_id": t1.task_id,
                }
            ),
        },
    )
    assert proc_2.returncode == 82
    assert hit_2.exists()
    slot_2 = read_gather_slot(g1.shared_root, "g1")
    assert slot_2 is not None and slot_2.state == "arming"
    assert load_task(g1, t1.task_id).gather_target == "g1"

    rec_2 = reconcile_gather_slot(g1, "g1")
    assert rec_2.mutated is True
    slot_2_after = read_gather_slot(g1.shared_root, "g1")
    assert slot_2_after is not None and slot_2_after.state == "active"
    assert load_task(g1, t1.task_id).gather_target == "g1"

    # 3. Crash after claim commit before sidecar unlink -> fresh reconciliation cleans stale sidecar without harming newer generation.
    raw_claim = _make_claim_payload(
        g1,
        rt1,
        load_task(g1, t1.task_id),
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1, 2),
        kind="active_gather_target",
        gather_slot=slot_2_after,
    )
    crash_claim_script = """
import json, os
from pathlib import Path
import qqtools.plugins.qexp.runtime.execution_transitions as et
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_claim_op
from qqtools.plugins.qexp.agent.project_io.protocol.records import ProjectIORequest
from tests.integration.qexp.kernel_test_support import maybe_crash_at

p = json.loads(os.environ["CRASH_PAYLOAD"])
orig_unlink = et.unlink_gather_slot_if_matches

def crash_on_unlink(*args, **kwargs):
    maybe_crash_at("before_claim_sidecar_unlink", mode="exit", exit_code=83)
    return orig_unlink(*args, **kwargs)

et.unlink_gather_slot_if_matches = crash_on_unlink
req = ProjectIORequest.from_dict({"project_io_request": p["request"]})
_scheduler_claim_op(req, Path(p["runtime_root"]), json.loads(p["paths_json"]), MutationFence(request=req, runtime_root=Path(p["runtime_root"]), paths={k: Path(v) for k, v in json.loads(p["paths_json"]).items()}))
"""
    hit_3 = tmp_path / "hit_claim.json"
    proc_3 = run_with_crash_injection(
        [sys.executable, "-c", crash_claim_script],
        target_point="before_claim_sidecar_unlink",
        hit_marker_path=hit_3,
        env={
            "PYTHONPATH": f"{_PROJECT_SRC}{os.pathsep}{_TESTS_ROOT}",
            "CRASH_PAYLOAD": json.dumps(
                {
                    "runtime_root": str(rt1.root),
                    "paths_json": json.dumps({k: str(v) for k, v in rt1.paths.items()}),
                    "request": raw_claim,
                }
            ),
        },
    )
    assert proc_3.returncode == 83
    assert hit_3.exists()
    assert load_task(g1, t1.task_id).state["projection"] == "running"
    assert load_task(g1, t1.task_id).gather_state is None
    assert read_gather_slot(g1.shared_root, "g1") is not None

    rec_3 = reconcile_gather_slot(g1, "g1")
    assert rec_3.action == "unlinked_stale_lookup"
    assert rec_3.mutated is True
    assert read_gather_slot(g1.shared_root, "g1") is None
