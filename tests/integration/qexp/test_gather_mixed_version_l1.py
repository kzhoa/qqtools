"""Wave 5 Card V1: L1 mixed-version compatibility, capability gate, wire shim, and offline target release."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers import maintenance_ops, scheduler_ops
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, read_gather_slot
from qqtools.plugins.qexp.runtime.paths import machine_registration_path, shared_paths, task_path
from qqtools.plugins.qexp.runtime.project_format import (
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    read_project_required_capabilities,
)
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex, bucket_address_for_task
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.task_queue_controls import arm_task_gather, ungather_task
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _write_machine_registration_and_snapshots(
    cfg: RootConfig,
    rt: MachineRuntime,
    *,
    machine_name: str,
    reg_gen: str,
    writer_capabilities: list[str],
    reg_state: str = "eligible",
    expires_delta: timedelta = timedelta(hours=1),
    visible_gpus: list[int] | None = None,
) -> None:
    now = datetime.now(timezone.utc)
    project_id = compute_project_id(cfg.shared_root)
    reg_doc: dict[str, Any] = {
        "registration": {
            "version": 1,
            "project_id": project_id,
            "shared_root": str(cfg.shared_root),
            "machine_name": machine_name,
            "generation": reg_gen,
            "runtime_instance_id": rt.instance_id,
            "runtime_root": str(rt.root),
            "state": reg_state,
            "eligibility_expires_at": (now + expires_delta).isoformat().replace("+00:00", "Z"),
            "recovery_prepared": True,
        }
    }
    if reg_state == "retired":
        reg_doc["registration"].update(
            {
                "retired_generation": reg_gen,
                "retired_at": now.isoformat().replace("+00:00", "Z"),
                "retired_by_machine": "g2",
                "retired_reason": "offline_retired",
            }
        )
    atomic_replace(machine_registration_path(cfg.shared_root, machine_name), reg_doc)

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
                "instance_id": rt.instance_id,
                "pid": 4444,
                "configured_mode": "active",
                "observed_state": "idle",
                "started_at": (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": now.isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": 10.0,
                "registration_generation": reg_gen,
                "writer_capabilities": writer_capabilities,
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


def _frozen_v146_task_payload(
    *,
    task_id: str,
    project_root: Path,
    machine_name: str,
    queue_rank: int,
    requested_gpus: int = 1,
) -> dict[str, Any]:
    """Shallow-clone-safe frozen v1.4.6 TaskRecord payload (no gather key in scheduling)."""
    rec = TaskRecord.new_ranked(
        task_id=task_id,
        machine=machine_name,
        spec=TaskSpec(
            command=["echo", "v146"],
            working_directory=str(project_root),
            lane="gpu",
            requested_gpus=requested_gpus,
        ),
        queue_rank=queue_rank,
        group_name=None,
        placement_mode="machines",
        placement_machines=["g1", "g2"],
        name=f"v146-{task_id}",
    )
    rec.ready_generation = 1
    payload = rec.to_dict()
    return payload


def _make_v146_wire_request(
    cfg: RootConfig,
    rt: MachineRuntime,
    *,
    project_id: str,
    reg_gen: str,
    op_kind: str,
    params: dict[str, Any],
    provisional_offer_id: str | None = None,
    executor_epoch: str = "d" * 32,
    request_id: str | None = None,
) -> ProjectIORequest:
    raw = {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": rt.instance_id,
        "executor_epoch": executor_epoch,
        "request_id": request_id or uuid.uuid4().hex,
        "operation_kind": op_kind,
        "project_id": project_id,
        "canonical_shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "registry_revision": 1,
        "source_revisions": {},
        "provisional_offer_id": provisional_offer_id,
        "prepared_at": utc_now(),
        "parameters": params,
    }
    return ProjectIORequest.from_dict(json.loads(json.dumps({"project_io_request": raw})))


def test_l1_no_project_bump_capability_gate_frozen_v146_and_wire_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify L1 Project capability stability, fail-closed target gate, frozen v1.4.6 peer, and QQTOOLS-COMPAT-0037."""
    proj = (tmp_path / "proj").resolve()
    shared = proj / ".qexp"

    rt_g1 = MachineRuntime(tmp_path / "rt_g1")
    initialize_machine(rt_g1, "g1")
    cfg_g1 = init_shared_root(shared, "g1", runtime_root=rt_g1.root)
    activate_ranked_queue(cfg_g1)
    b_g1 = rt_g1.add_binding(shared, "g1")
    project_id = b_g1.project_id

    rt_g2 = MachineRuntime(tmp_path / "rt_g2")
    initialize_machine(rt_g2, "g2")
    init_shared_root(shared, "g2", runtime_root=rt_g2.root)
    b_g2 = rt_g2.add_binding(shared, "g2")
    cfg_g2 = RootConfig.from_canonical_paths(shared, proj, "g2", rt_g2.project_paths(project_id)["root"])

    # 1. Project required_capabilities remains ["task-events-v1", "ranked-queue-v1"].
    assert read_project_required_capabilities(cfg_g1) == frozenset({TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY})

    # 2. Target g1 initially lacks "gather-v1" in agent.json::writer_capabilities -> `qexp task gather` fails closed.
    _write_machine_registration_and_snapshots(
        cfg_g1, rt_g1, machine_name="g1", reg_gen=b_g1.generation, writer_capabilities=[RANKED_QUEUE_CAPABILITY]
    )
    _write_machine_registration_and_snapshots(
        cfg_g2, rt_g2, machine_name="g2", reg_gen=b_g2.generation, writer_capabilities=[RANKED_QUEUE_CAPABILITY]
    )

    t_wide = submit(
        cfg_g1,
        ["echo", "wide-4g"],
        name="wide-4g",
        requested_gpus=4,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )

    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(rt_g1.root))
    capsys.readouterr()
    code = main(["task", "gather", t_wide.task_id, "--worker", "g1", "-p", str(proj), "--json"])
    assert code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["failed"][0]["reason"] == "missing_gather_capability"
    assert load_task(cfg_g1, t_wide.task_id).gather_state is None
    assert read_gather_slot(shared, "g1") is None
    assert read_project_required_capabilities(cfg_g1) == frozenset({TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY})

    # 3. Upgrade g1 to advertise "gather-v1" while g2 remains on frozen v1.4.6 capabilities.
    _write_machine_registration_and_snapshots(
        cfg_g1,
        rt_g1,
        machine_name="g1",
        reg_gen=b_g1.generation,
        writer_capabilities=[RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
    )
    arm_res = arm_task_gather(cfg_g1, t_wide.task_id, "g1")
    assert len(arm_res["accepted"]) == 1
    assert read_project_required_capabilities(cfg_g1) == frozenset({TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY})

    # 4. Committed v1.4.6-compatible TaskRecord is readable and schedulable on g2,
    #    while g1's gathered Task is excluded on non-target peer g2.
    v146_task = submit(
        cfg_g2,
        ["echo", "v146"],
        name="v146-task",
        requested_gpus=1,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )
    v146_tid = v146_task.task_id

    # 5. QQTOOLS-COMPAT-0037: v1.4.6-style controller request (cursor_namespace, no visible_gpus) on target g1
    #    behaves conservatively (unresolved) without fabricating permissive capacity.
    req_g1_obs = _make_v146_wire_request(
        cfg_g1,
        rt_g1,
        project_id=project_id,
        reg_gen=b_g1.generation,
        op_kind="scheduler_observe",
        params={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": f"scheduler-{project_id}-primary-gpu",
            "free_capacity": 4,
        },
    )
    ev_g1_obs = scheduler_ops._scheduler_observe(req_g1_obs, rt_g1.root)
    res_g1_obs = ProjectIOResult(
        request=req_g1_obs, status="completed", reason_code=None, completed_at=utc_now(), evidence=ev_g1_obs
    )
    assert res_g1_obs.evidence["outcome"] == "none"
    assert res_g1_obs.evidence["reason"] == "candidate_unresolved"

    cap_digest = hashlib.sha256(b"v146-cap").hexdigest()
    req_g1_pd = _make_v146_wire_request(
        cfg_g1,
        rt_g1,
        project_id=project_id,
        reg_gen=b_g1.generation,
        op_kind="scheduler_primary_probe",
        params={
            "machine_name": "g1",
            "lane": "gpu",
            "round_id": "e" * 32,
            "phase": "scan",
            "capacity_digest": cap_digest,
            "visible_capacity": 4,
            "free_capacity": 4,
            "group_gpu_usage": {},
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
        },
    )
    ev_g1_pd = scheduler_ops._scheduler_primary_probe(req_g1_pd, rt_g1.root)
    assert ev_g1_pd["demand"] == "unresolved"

    req_g1_q = _make_v146_wire_request(
        cfg_g1,
        rt_g1,
        project_id=project_id,
        reg_gen=b_g1.generation,
        op_kind="idle_job_probe",
        params={
            "machine_name": "g1",
            "gpu_capacity": 4,
            "cpu_capacity": 0,
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
        },
    )
    ev_g1_q = scheduler_ops._scheduler_quiescence_probe(req_g1_q, rt_g1.root)
    assert ev_g1_q["state"] == "pending"

    # Non-target v1.4.6-style peer g2 skips gathered t_wide and observes frozen v146_task!
    req_g2_obs = _make_v146_wire_request(
        cfg_g2,
        rt_g2,
        project_id=project_id,
        reg_gen=b_g2.generation,
        op_kind="scheduler_observe",
        params={
            "machine_name": "g2",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": f"scheduler-{project_id}-primary-gpu",
            "free_capacity": 4,
        },
    )
    ev_g2_obs = scheduler_ops._scheduler_observe(req_g2_obs, rt_g2.root)
    assert ev_g2_obs["outcome"] == "candidate"
    assert ev_g2_obs["candidate"]["task_id"] == v146_tid

    # Ungather leaves Project capabilities untouched.
    ungather_task(cfg_g1, t_wide.task_id)
    assert read_project_required_capabilities(cfg_g1) == frozenset({TASK_EVENTS_CAPABILITY, RANKED_QUEUE_CAPABILITY})


def test_l1_offline_expired_target_auto_released_by_upgraded_peer_maintenance(tmp_path: Path) -> None:
    """Verify upgraded peer maintenance auto-releases an offline/expired target Gather even with 0 free GPUs."""
    proj = (tmp_path / "proj").resolve()
    shared = proj / ".qexp"

    rt_g1 = MachineRuntime(tmp_path / "rt_g1")
    initialize_machine(rt_g1, "g1")
    cfg_g1 = init_shared_root(shared, "g1", runtime_root=rt_g1.root)
    activate_ranked_queue(cfg_g1)
    b_g1 = rt_g1.add_binding(shared, "g1")
    project_id = b_g1.project_id

    rt_g2 = MachineRuntime(tmp_path / "rt_g2")
    initialize_machine(rt_g2, "g2")
    init_shared_root(shared, "g2", runtime_root=rt_g2.root)
    b_g2 = rt_g2.add_binding(shared, "g2")
    cfg_g2 = RootConfig.from_canonical_paths(shared, proj, "g2", rt_g2.project_paths(project_id)["root"])

    _write_machine_registration_and_snapshots(
        cfg_g1,
        rt_g1,
        machine_name="g1",
        reg_gen=b_g1.generation,
        writer_capabilities=[RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
    )
    _write_machine_registration_and_snapshots(
        cfg_g2,
        rt_g2,
        machine_name="g2",
        reg_gen=b_g2.generation,
        writer_capabilities=[RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
        visible_gpus=[],  # Even with 0 free GPUs on g2, maintenance runs!
    )

    t_pooled = submit(
        cfg_g1,
        ["echo", "pooled"],
        name="pooled-4g",
        requested_gpus=4,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )
    arm_res = arm_task_gather(cfg_g1, t_pooled.task_id, "g1")
    assert len(arm_res["accepted"]) == 1
    assert read_gather_slot(shared, "g1") is not None

    # Expire g1's registration while g1 is offline.
    _write_machine_registration_and_snapshots(
        cfg_g1,
        rt_g1,
        machine_name="g1",
        reg_gen=b_g1.generation,
        writer_capabilities=[RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
        reg_state="eligible",
        expires_delta=timedelta(minutes=-10),
    )

    # Upgraded peer g2 runs maintenance via ProjectIO maintenance_ops handler.
    rev_g2, _ = rt_g2.load_registry()
    executor = ProjectIOExecutor(rt_g2)
    executor.begin_epoch()
    try:
        req_maint = executor.prepare_maintenance_descriptor_advance(b_g2, rev_g2)
        ev_maint = maintenance_ops._maintenance_descriptor_advance(
            req_maint,
            rt_g2.root,
            executor.paths,
            MutationFence(request=req_maint, runtime_root=rt_g2.root, paths=executor.paths),
        )
    finally:
        executor.shutdown()
    assert ev_maint["maintenance_state"] in {"idle", "active", "completed"}
    assert read_gather_slot(shared, "g1") is None
    assert load_task(cfg_g2, t_pooled.task_id).gather_state is None

    # Confirm t_pooled is now eligible in g2's bucket.
    addr = bucket_address_for_task(load_task(cfg_g2, t_pooled.task_id))
    assert addr is not None


def test_l1_v146_claim_result_decoder_accepts_translated_gather_denial(tmp_path: Path) -> None:
    """F-10/F-18: Historical v1.4.6 claim requests receive v1.4.6-accepted reason codes."""
    frozen_v146_claim_reasons = frozenset(
        {
            "attempt_logs_unverified",
            "candidate_stale",
            "task_changed",
            "ready_changed",
            "dependency_not_ready",
            "group_changed",
            "admission_role_changed",
            "borrow_admission_unavailable",
            "offer_mismatch",
            "scheduling_model_mismatch",
            "gather_non_target",
            "gather_changed",
            "candidate_invalid",
        }
    )

    proj = (tmp_path / "proj").resolve()
    shared = proj / ".qexp"
    rt_g1 = MachineRuntime(tmp_path / "rt_g1")
    initialize_machine(rt_g1, "g1")
    cfg_g1 = init_shared_root(shared, "g1", runtime_root=rt_g1.root)
    activate_ranked_queue(cfg_g1)
    b_g1 = rt_g1.add_binding(shared, "g1")
    project_id = b_g1.project_id

    _write_machine_registration_and_snapshots(
        cfg_g1,
        rt_g1,
        machine_name="g1",
        reg_gen=b_g1.generation,
        writer_capabilities=[RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY],
        visible_gpus=[0, 1, 2, 3],
    )

    t_gather = submit(cfg_g1, ["echo", "gather"], requested_gpus=4, placement={"mode": "machines", "machines": ["g1"]})
    arm_res = arm_task_gather(cfg_g1, t_gather.task_id, "g1")
    assert len(arm_res["accepted"]) == 1

    t_comp = submit(cfg_g1, ["echo", "comp"], requested_gpus=2, placement={"mode": "machines", "machines": ["g1"]})
    comp_loaded = load_task(cfg_g1, t_comp.task_id)
    executor = ProjectIOExecutor(rt_g1)
    executor.begin_epoch()
    try:
        comp_addr = bucket_address_for_task(comp_loaded)
        assert comp_addr is not None
        candidate = {
            "scheduling_model": "ranked_queue_v1",
            "kind": "ready_v3_bucket_entry",
            "lane": "gpu",
            "admission_role": "primary",
            "task_id": comp_loaded.task_id,
            "task_revision": int(comp_loaded.meta["revision"]),
            "ready_generation": int(comp_loaded.ready_generation),
            "queue_rank": int(comp_loaded.queue_rank),
            "bucket_key": comp_addr.bucket_key,
            "bucket_revision": 0,
            "attempt_id": f"{comp_loaded.task_id}-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
            "requested_gpus": 2,
            "requested_cpus": 0,
            "group_name": None,
            "group_revision": None,
            "group_dispatch_epoch": None,
            "group_worker_set_epoch": None,
            "worker_state_epoch": None,
            "worker_scheduling_role": None,
            "gpu_limit_gpus": None,
        }
        offer = {
            "offer_id": "a" * 16,
            "acquisition_id": "b" * 16,
            "reservation_id": "a" * 16,
            "executor_epoch": executor._load_epoch().executor_epoch,
            "request_id": "c" * 32,
            "project_id": project_id,
            "shared_root": str(shared),
            "registration_generation": b_g1.generation,
            "task_id": comp_loaded.task_id,
            "attempt_id": f"{comp_loaded.task_id}-attempt-1",
            "attempt_number": 1,
            "fencing_token": 1,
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
        # Historical v1.4.6 claim request: carries "cursor": None and lacks modern capacity fields.
        req_claim = _make_v146_wire_request(
            cfg_g1,
            rt_g1,
            project_id=project_id,
            reg_gen=b_g1.generation,
            op_kind="scheduler_claim",
            provisional_offer_id="a" * 16,
            executor_epoch=offer["executor_epoch"],
            request_id=offer["request_id"],
            params={
                "machine_name": "g1",
                "lane": "gpu",
                "admission_role": "primary",
                "candidate": candidate,
                "offer": offer,
                "cursor": None,
            },
        )
        res = scheduler_ops._scheduler_claim_op(
            req_claim,
            rt_g1.root,
            executor.paths,
            MutationFence(request=req_claim, runtime_root=rt_g1.root, paths=executor.paths),
        )
    finally:
        executor.shutdown()

    assert res["outcome"] == "no_claim"
    assert res["cursor_routes"] is None
    assert res["reason"] in frozen_v146_claim_reasons, res
    assert res["reason"] == "gather_changed"
