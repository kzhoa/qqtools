"""Integration tests for Wave 3 C1: serialized scheduler_claim round-trips, multi-process races, and crash recovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_claim_op
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIOEpoch,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.task import submit
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.gather import (
    GatherSlotRecord,
    allocate_gather_generation,
    new_gather_id,
    read_gather_slot,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.gather_recovery import reconcile_gather_slot
from qqtools.plugins.qexp.runtime.locks import gather_slot_lock
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task
from qqtools.plugins.qexp.runtime.records import TaskRecord, utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import GatherOverlay, set_gather_overlay
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
from tests.integration.qexp.kernel_test_support import FileEventBarrier, run_with_crash_injection

_PROJECT_SRC = str(Path(__file__).resolve().parents[3] / "src")
_TESTS_ROOT = str(Path(__file__).resolve().parents[3])


def _setup_cluster(
    tmp_path: Path,
    *,
    machines: tuple[str, ...] = ("g1", "g2"),
    visible_gpus: tuple[int, ...] = (0, 1, 2, 3),
) -> tuple[dict[str, RootConfig], dict[str, MachineRuntime], str, dict[str, str]]:
    proj = tmp_path.resolve() / "proj"
    shared = proj / ".qexp"
    cfgs: dict[str, RootConfig] = {}
    runtimes: dict[str, MachineRuntime] = {}
    reg_gens: dict[str, str] = {}

    m0 = machines[0]
    rt0_root = tmp_path.resolve() / f"runtime_{m0}"
    rt0 = MachineRuntime(rt0_root)
    initialize_machine(rt0, m0)
    init_shared_root(shared, m0, runtime_root=rt0.root)
    binding0 = rt0.add_binding(shared, m0)
    project_id = binding0.project_id

    for idx, machine in enumerate(machines):
        if idx == 0:
            rt = rt0
            reg_gen = binding0.generation
        else:
            rt = MachineRuntime(tmp_path.resolve() / f"runtime_{machine}")
            initialize_machine(rt, machine)
            binding = rt.add_binding(shared, machine)
            reg_gen = binding.generation

        proj_paths = rt.project_paths(project_id)
        cfg = RootConfig.from_canonical_paths(shared, proj, machine, proj_paths["root"])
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
            pid=2000 + idx,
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
        runtimes[machine] = rt
        reg_gens[machine] = reg_gen

    return cfgs, runtimes, project_id, reg_gens


def _make_claim_request(
    cfg: RootConfig,
    rt: MachineRuntime,
    task: TaskRecord,
    *,
    project_id: str,
    reg_gen: str,
    gpu_ids: tuple[int, ...],
    kind: str,
    gather_slot: GatherSlotRecord | None = None,
    request_id: str | None = None,
) -> ProjectIORequest:
    request_id = request_id or uuid.uuid4().hex
    attempt_num = int(task.attempt_control["next_attempt_number"])
    attempt_id = f"{task.task_id}-attempt-{attempt_num}"
    token = int(task.claim_control["fencing_epoch"]) + 1
    res_id = uuid.uuid4().hex[:16]
    acq_id = uuid.uuid4().hex[:16]
    epoch = "a" * 32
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
    raw_req = {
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
    # Round-trip through JSON serialization + ProjectIORequest validation/freezing.
    decoded = json.loads(json.dumps({"project_io_request": raw_req}))
    return ProjectIORequest.from_dict(decoded)


def _arm_gather(cfg: RootConfig, task: TaskRecord, *, project_id: str, reg_gen: str) -> GatherSlotRecord:
    with authority_locks(cfg, task, gather_machines=(cfg.machine_name,)):
        fresh = load_task(cfg, task.task_id)
        gen = allocate_gather_generation(cfg.shared_root, cfg.machine_name)
        gid = new_gather_id()
        set_gather_overlay(
            fresh,
            GatherOverlay(gather_id=gid, target_machine=cfg.machine_name, generation=gen),
            bump_ready_generation=True,
        )
        fresh.meta["revision"] += 1
        fresh.meta["updated_at"] = utc_now()
        save_task(cfg, fresh)
        slot = GatherSlotRecord(
            schema_version=1,
            state="active",
            project_id=project_id,
            machine_name=cfg.machine_name,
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


def test_serialized_frozen_scheduler_claim_request_roundtrips(tmp_path: Path) -> None:
    cfgs, runtimes, project_id, reg_gens = _setup_cluster(tmp_path, machines=("g1",))
    cfg = cfgs["g1"]
    rt = runtimes["g1"]

    t_target = submit(cfg, ["echo", "t"], requested_gpus=3, placement={"mode": "machines", "machines": ["g1"]})
    t_comp = submit(cfg, ["echo", "s"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})

    # Pre-build competitor ready_v3_bucket_entry request before Gather is armed.
    req_comp = _make_claim_request(
        cfg,
        rt,
        load_task(cfg, t_comp.task_id),
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1),
        kind="ready_v3_bucket_entry",
    )
    slot = _arm_gather(cfg, t_target, project_id=project_id, reg_gen=reg_gens["g1"])
    gathered = load_task(cfg, t_target.task_id)

    # 1. Competitor fails with held_by_gather through full _scheduler_claim_op + ProjectIOResult validation.
    comp_ev = _scheduler_claim_op(
        req_comp, rt.root, rt.paths, MutationFence(request=req_comp, runtime_root=rt.root, paths=rt.paths)
    )
    comp_res = ProjectIOResult.from_dict(
        json.loads(
            json.dumps(
                ProjectIOResult(
                    request=req_comp,
                    status="completed",
                    reason_code=None,
                    completed_at=utc_now(),
                    evidence=comp_ev,
                ).to_dict()
            )
        )
    )
    assert comp_res.evidence["outcome"] == "no_claim"
    assert comp_res.evidence["reason"] == "held_by_gather"

    # 2. Target with ready_v3_bucket_entry fails with gather_changed through full ProjectIOResult.
    req_bucket_target = _make_claim_request(
        cfg,
        rt,
        gathered,
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1, 2),
        kind="ready_v3_bucket_entry",
    )
    bucket_ev = _scheduler_claim_op(
        req_bucket_target,
        rt.root,
        rt.paths,
        MutationFence(request=req_bucket_target, runtime_root=rt.root, paths=rt.paths),
    )
    bucket_res = ProjectIOResult(
        request=req_bucket_target,
        status="completed",
        reason_code=None,
        completed_at=utc_now(),
        evidence=bucket_ev,
    )
    assert bucket_res.evidence["outcome"] == "no_claim"
    assert bucket_res.evidence["reason"] == "gather_changed"

    # 3. Target with active_gather_target succeeds through full ProjectIOResult round-trip.
    req_gather_target = _make_claim_request(
        cfg,
        rt,
        gathered,
        project_id=project_id,
        reg_gen=reg_gens["g1"],
        gpu_ids=(0, 1, 2),
        kind="active_gather_target",
        gather_slot=slot,
    )
    target_ev = _scheduler_claim_op(
        req_gather_target,
        rt.root,
        rt.paths,
        MutationFence(request=req_gather_target, runtime_root=rt.root, paths=rt.paths),
    )
    target_res = ProjectIOResult.from_dict(
        json.loads(
            json.dumps(
                ProjectIOResult(
                    request=req_gather_target,
                    status="completed",
                    reason_code=None,
                    completed_at=utc_now(),
                    evidence=target_ev,
                ).to_dict()
            )
        )
    )
    assert target_res.evidence["outcome"] == "claimed"
    assert load_task(cfg, t_target.task_id).gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") is None


def test_multiprocess_race_gather_vs_nontarget_claim_and_competitor_claim(tmp_path: Path) -> None:
    cfgs, _rts, project_id, reg_gens = _setup_cluster(tmp_path, machines=("g1", "g2"))
    g1, g2 = cfgs["g1"], cfgs["g2"]

    t = submit(
        g1,
        ["echo", "race-t"],
        requested_gpus=3,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )
    s = submit(
        g1,
        ["echo", "race-s"],
        requested_gpus=2,
        placement={"mode": "machines", "machines": ["g1"]},
    )

    t_loaded = load_task(g1, t.task_id)
    s_loaded = load_task(g1, s.task_id)

    def _cand_offer(cfg: RootConfig, rec: TaskRecord, reg_gen: str, gpus: tuple[int, ...]) -> tuple[dict, dict]:
        num = int(rec.attempt_control["next_attempt_number"])
        aid = f"{rec.task_id}-attempt-{num}"
        tok = int(rec.claim_control["fencing_epoch"]) + 1
        rid = f"res_{rec.task_id}_{cfg.machine_name}"
        return (
            {
                "scheduling_model": "ranked_queue_v1",
                "kind": "ready_v3_bucket_entry",
                "task_id": rec.task_id,
                "task_revision": int(rec.meta["revision"]),
                "ready_generation": int(rec.ready_generation),
                "queue_rank": int(rec.queue_rank or 0),
                "lane": "gpu",
                "admission_role": "primary",
                "requested_gpus": int(rec.spec.requested_gpus or 0),
                "requested_cpus": 0,
                "group_name": None,
                "attempt_number": num,
                "attempt_id": aid,
                "fencing_token": tok,
                "bucket_key": bucket_address_for_task(rec).bucket_key,
                "bucket_revision": 0,
            },
            {
                "offer_id": rid,
                "acquisition_id": f"acq_{rid}",
                "reservation_id": rid,
                "executor_epoch": "e" * 32,
                "request_id": f"req_{rid}",
                "project_id": project_id,
                "shared_root": str(cfg.shared_root),
                "registration_generation": reg_gen,
                "task_id": rec.task_id,
                "attempt_id": aid,
                "attempt_number": num,
                "fencing_token": tok,
                "lane": "gpu",
                "gpu_ids": list(gpus),
                "cpu_slots": 0,
                "group_name": None,
                "group_dispatch_epoch": None,
                "group_worker_set_epoch": None,
                "worker_state_epoch": None,
                "worker_scheduling_role": None,
                "gpu_limit_gpus": None,
                "admitted_as_borrow": False,
            },
        )

    t_cand, t_offer = _cand_offer(g2, t_loaded, reg_gens["g2"], (0, 1, 2))
    s_cand, s_offer = _cand_offer(g1, s_loaded, reg_gens["g1"], (0, 1))

    gather_script = """
import json, os
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.gather import GatherSlotRecord, allocate_gather_generation, new_gather_id, write_gather_slot
from qqtools.plugins.qexp.runtime.locks import gather_slot_lock
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import GatherOverlay, set_gather_overlay
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from tests.integration.qexp.kernel_test_support import FileEventBarrier

p = json.loads(os.environ["RACE_PAYLOAD"])
cfg = RootConfig.from_canonical_paths(Path(p["shared_root"]), Path(p["project_root"]), p["machine_name"], Path(p["runtime_root"]))
FileEventBarrier(Path(p["ready_path"])).signal({"pid": os.getpid()})
FileEventBarrier(Path(p["go_path"])).wait(timeout=15.0)
task = load_task(cfg, p["task_id"])
with authority_locks(cfg, task, gather_machines=(p["machine_name"],)):
    fresh = load_task(cfg, p["task_id"])
    if fresh.state["projection"] != "queued":
        Path(p["out_path"]).write_text(json.dumps({"outcome": "rejected_not_queued"}), encoding="utf-8")
    else:
        gen = allocate_gather_generation(cfg.shared_root, p["machine_name"])
        gid = new_gather_id()
        set_gather_overlay(fresh, GatherOverlay(gather_id=gid, target_machine=p["machine_name"], generation=gen), bump_ready_generation=True)
        fresh.meta["revision"] += 1
        fresh.meta["updated_at"] = utc_now()
        save_task(cfg, fresh)
        write_gather_slot(cfg.shared_root, GatherSlotRecord(
            schema_version=1, state="active", project_id=p["project_id"], machine_name=p["machine_name"],
            registration_generation=p["reg_gen"], task_id=fresh.task_id, group_name=None,
            requested_gpus=int(fresh.spec.requested_gpus), gather_id=gid, generation=gen,
            created_at=utc_now(), created_by_machine=p["machine_name"],
        ))
        Path(p["out_path"]).write_text(json.dumps({"outcome": "armed", "gather_id": gid, "generation": gen}), encoding="utf-8")
"""

    claim_script = """
import json, os
from pathlib import Path
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
from tests.integration.qexp.kernel_test_support import FileEventBarrier

p = json.loads(os.environ["RACE_PAYLOAD"])
cfg = RootConfig.from_canonical_paths(Path(p["shared_root"]), Path(p["project_root"]), p["machine_name"], Path(p["runtime_root"]))
FileEventBarrier(Path(p["ready_path"])).signal({"pid": os.getpid()})
FileEventBarrier(Path(p["go_path"])).wait(timeout=15.0)
res = claim_project_io_candidate(
    cfg, p["candidate"], p["offer"],
    project_id=p["project_id"], registration_generation=p["reg_gen"],
    admission_role="primary", source_revisions={}, mutation_fence=lambda: None,
)
Path(p["out_path"]).write_text(json.dumps(res), encoding="utf-8")
"""

    go_path = tmp_path / "go.json"
    procs: list[tuple[str, subprocess.Popen[str], Path]] = []
    specs = [
        (
            "gather_t",
            gather_script,
            {
                "project_root": str(g1.project_root),
                "shared_root": str(g1.shared_root),
                "runtime_root": str(g1.runtime_root),
                "machine_name": "g1",
                "project_id": project_id,
                "reg_gen": reg_gens["g1"],
                "task_id": t.task_id,
            },
        ),
        (
            "claim_t_g2",
            claim_script,
            {
                "project_root": str(g2.project_root),
                "shared_root": str(g2.shared_root),
                "runtime_root": str(g2.runtime_root),
                "machine_name": "g2",
                "project_id": project_id,
                "reg_gen": reg_gens["g2"],
                "candidate": t_cand,
                "offer": t_offer,
            },
        ),
        (
            "claim_s_g1",
            claim_script,
            {
                "project_root": str(g1.project_root),
                "shared_root": str(g1.shared_root),
                "runtime_root": str(g1.runtime_root),
                "machine_name": "g1",
                "project_id": project_id,
                "reg_gen": reg_gens["g1"],
                "candidate": s_cand,
                "offer": s_offer,
            },
        ),
    ]

    for name, script, payload in specs:
        ready_p = tmp_path / f"{name}_ready.json"
        out_p = tmp_path / f"{name}_out.json"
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

    # Linearization invariants:
    # 1. T cannot be both gathered on g1 and claimed on g2!
    if results["gather_t"]["outcome"] == "armed":
        assert results["claim_t_g2"]["outcome"] == "no_claim"
        assert results["claim_t_g2"]["reason"] in {"task_changed", "ready_changed", "gather_non_target"}
        # If S ran after Gather armed, S must be blocked by held_by_gather.
        if results["claim_s_g1"]["outcome"] == "no_claim":
            assert results["claim_s_g1"]["reason"] == "held_by_gather"
    else:
        assert results["gather_t"]["outcome"] == "rejected_not_queued"
        assert results["claim_t_g2"]["outcome"] == "claimed"


def test_crash_after_claim_commit_before_sidecar_unlink_and_aba_recovery(tmp_path: Path) -> None:
    cfgs, _rts, project_id, reg_gens = _setup_cluster(tmp_path, machines=("g1",))
    cfg = cfgs["g1"]

    t = submit(cfg, ["echo", "crash-claim"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    slot = _arm_gather(cfg, t, project_id=project_id, reg_gen=reg_gens["g1"])
    gathered = load_task(cfg, t.task_id)

    attempt_num = 1
    attempt_id = f"{t.task_id}-attempt-1"
    token = int(gathered.claim_control["fencing_epoch"]) + 1
    cand = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "active_gather_target",
        "task_id": t.task_id,
        "task_revision": int(gathered.meta["revision"]),
        "ready_generation": int(gathered.ready_generation),
        "queue_rank": int(gathered.queue_rank or 0),
        "lane": "gpu",
        "admission_role": "primary",
        "requested_gpus": 2,
        "requested_cpus": 0,
        "group_name": None,
        "attempt_number": attempt_num,
        "attempt_id": attempt_id,
        "fencing_token": token,
        "gather_id": slot.gather_id,
        "gather_generation": slot.generation,
    }
    offer = {
        "offer_id": "res_crash_1",
        "acquisition_id": "acq_crash_1",
        "reservation_id": "res_crash_1",
        "executor_epoch": "e" * 32,
        "request_id": "req_crash_1",
        "project_id": project_id,
        "shared_root": str(cfg.shared_root),
        "registration_generation": reg_gens["g1"],
        "task_id": t.task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_num,
        "fencing_token": token,
        "lane": "gpu",
        "gpu_ids": [0, 1],
        "cpu_slots": 0,
        "group_name": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admitted_as_borrow": False,
    }

    crash_script = """
import json, os
from pathlib import Path
import qqtools.plugins.qexp.runtime.execution_transitions as et
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate
from tests.integration.qexp.kernel_test_support import maybe_crash_at

p = json.loads(os.environ["CRASH_PAYLOAD"])
cfg = RootConfig.from_canonical_paths(Path(p["shared_root"]), Path(p["project_root"]), p["machine_name"], Path(p["runtime_root"]))
orig_unlink = et.unlink_gather_slot_if_matches

def crash_on_unlink(*args, **kwargs):
    maybe_crash_at("before_gather_sidecar_unlink", mode="exit", exit_code=86)
    return orig_unlink(*args, **kwargs)

et.unlink_gather_slot_if_matches = crash_on_unlink
claim_project_io_candidate(
    cfg, p["candidate"], p["offer"],
    project_id=p["project_id"], registration_generation=p["reg_gen"],
    admission_role="primary", source_revisions={}, mutation_fence=lambda: None,
)
"""
    hit_marker = tmp_path / "hit_unlink_crash.json"
    env = {
        "PYTHONPATH": f"{_PROJECT_SRC}{os.pathsep}{_TESTS_ROOT}",
        "CRASH_PAYLOAD": json.dumps(
            {
                "project_root": str(cfg.project_root),
                "shared_root": str(cfg.shared_root),
                "runtime_root": str(cfg.runtime_root),
                "machine_name": "g1",
                "project_id": project_id,
                "reg_gen": reg_gens["g1"],
                "candidate": cand,
                "offer": offer,
            }
        ),
    }
    proc = run_with_crash_injection(
        [sys.executable, "-c", crash_script],
        target_point="before_gather_sidecar_unlink",
        hit_marker_path=hit_marker,
        env=env,
    )
    assert proc.returncode == 86
    assert hit_marker.exists()

    # Authoritative Task claim committed & cleared scheduling.gather, while sidecar still exists.
    after_crash = load_task(cfg, t.task_id)
    assert after_crash.state["projection"] == "running"
    assert after_crash.gather_state is None
    assert read_gather_slot(cfg.shared_root, "g1") == slot

    # Maintenance recovery cleans up the stale sidecar.
    outcome = reconcile_gather_slot(cfg, "g1")
    assert outcome.action == "unlinked_stale_lookup"
    assert outcome.mutated is True
    assert read_gather_slot(cfg.shared_root, "g1") is None
