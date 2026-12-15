"""Wave 5 Card V1: End-to-end integration tests across the complete qexp-task-gather stack."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.fence import MutationFence
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_claim_op
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIOEpoch,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.cli.entrypoint import main
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.runtime.gather import GATHER_WRITER_CAPABILITY, read_gather_slot
from qqtools.plugins.qexp.runtime.paths import group_path, shared_paths
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task
from qqtools.plugins.qexp.runtime.records import TaskRecord, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import release, reserve
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors
from tests.helpers.qexp.scheduling import attached_project_io_executor
from tests.helpers.qexp.worker_diagnostics import describe_project_io_workers

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture(autouse=True)
def _cleanup_executors(monkeypatch: pytest.MonkeyPatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


def _setup_machine(
    tmp_path: Path, name: str, machine_name: str
) -> tuple[MachineRuntime, ProjectIOExecutor, ProjectIOController]:
    runtime = MachineRuntime(tmp_path / name)
    initialize_machine(runtime, machine_name, agent_mode="daemon")
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    return runtime, executor, controller


def _advance_until_validated(controller: ProjectIOController, bindings: Any, revision: int) -> None:
    target_ids = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        with controller.admission_turn():
            validated = controller.advance_binding_validation(bindings, revision)
        if target_ids.issubset(validated):
            return
        time.sleep(0.02)
    raise AssertionError(f"bindings did not validate: {describe_project_io_workers(controller.executor)}")


def _observe_working_set_activation(
    runtime: MachineRuntime, controller: ProjectIOController, bindings: Any, revision: int
) -> None:
    runtime.working_set.reconcile(bindings, revision=revision)
    selected = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        with controller.admission_turn():
            dispatch_loop._advance_activation_working_set(runtime, controller, revision, bindings)
        states = [
            runtime.working_set._states[runtime.working_set._identity(b)] for b in bindings if b.project_id in selected
        ]
        pending = [
            req
            for req in controller.executor.unresolved_requests()
            if req.project_id in selected and req.operation_kind.startswith("activation_")
        ]
        if (
            states
            and not pending
            and all(
                s.consumer_registered and s.activation_observed and not s.observation_due and not s.unknown
                for s in states
            )
        ):
            return
        time.sleep(0.02)
    raise AssertionError(f"activation not observed: {describe_project_io_workers(controller.executor)}")


def _publish_machine_state(
    cfg: RootConfig,
    rt: MachineRuntime,
    machine: str,
    project_id: str,
    reg_gen: str,
    *,
    visible: tuple[int, ...],
    reserved: tuple[int, ...] = (),
    external_busy: tuple[int, ...] = (),
    external_vram_policy: str = "ignore",
) -> None:
    cfg_m = RootConfig.from_canonical_paths(
        cfg.shared_root, cfg.project_root, machine, rt.project_paths(project_id)["root"]
    )
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    obs_id = f"obs_{machine}"
    atomic_replace(
        shared_paths(cfg.shared_root)["clock_observations"] / machine / f"{obs_id}.json",
        {
            "clock_observation": {
                "observation_id": obs_id,
                "provider": "test",
                "observed_at": now_iso,
                "status": "ok",
                "clock_error_bound_seconds": 1.0,
            }
        },
    )
    excluded = set(reserved) | (set(external_busy) if external_vram_policy == "skip-busy" else set())
    free = [g for g in visible if g not in excluded]
    ext_vram: dict[str, Any] = {
        "status": "available",
        "reason": None,
        "threshold_mib": 1024,
        "policy": external_vram_policy,
        "idle_job_gpu_ids": [],
        "busy_gpu_ids": list(external_busy),
        "blocked_gpu_ids": list(external_busy) if external_vram_policy == "skip-busy" else [],
    }
    publish_machine_snapshots(
        cfg_m,
        instance_id=rt.instance_id,
        pid=12345,
        agent_mode="active",
        observed_state="idle",
        active_attempt_ids=(),
        visible_gpu_ids=visible,
        reserved_gpu_ids=reserved,
        heartbeat_interval_seconds=10.0,
        started_at=now_iso,
        idle_since_at=now_iso,
        reservation_summaries=(),
        gpu_policy={
            "mode": "explicit",
            "source": "test",
            "visible_status": "available",
            "discovery_status": "available",
            "visible_gpu_ids": list(visible),
            "reserved_gpu_ids": list(reserved),
            "unreserved_gpu_ids": free,
            "draining_gpu_ids": [],
            "external_vram": ext_vram,
        },
        observed_at=now_iso,
    )
    state_dir = shared_paths(cfg.shared_root)["machines"] / machine / "state"
    for fname, key in (("agent.json", "agent"), ("gpu.json", "gpu")):
        p = state_dir / fname
        doc = read_json(p)
        doc[key]["registration_generation"] = reg_gen
        if key == "agent":
            doc[key]["writer_capabilities"] = [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY]
        atomic_replace(p, doc)


def _run_cli(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    runtime_root: Path,
    project_root: Path,
) -> tuple[int, str, str]:
    monkeypatch.setenv("QEXP_MACHINE_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.setenv("QEXP_RUNTIME_ROOT", str(runtime_root))
    monkeypatch.chdir(project_root)
    capsys.readouterr()
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _observe_once(
    rt: MachineRuntime,
    ctrl: ProjectIOController,
    binding: Any,
    rev: int,
    *,
    lane: str = "gpu",
    admission_role: str = "primary",
    free_capacity: int,
    group_gpu_usage: dict[str, dict[str, int]] | None = None,
    capacity_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rt.working_set.begin_turn(binding, "scheduler")
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        with ctrl.admission_turn():
            batch = ctrl.advance_scheduler_observations(
                [binding],
                rev,
                lane=lane,
                admission_role=admission_role,
                free_capacity=free_capacity,
                group_gpu_usage=group_gpu_usage,
                capacity_evidence=capacity_evidence,
            )
            if binding.project_id in batch:
                return dict(batch[binding.project_id])
        time.sleep(0.02)
    raise AssertionError(f"observe timed out for {binding.project_id} lane={lane}")


def _training_from_observation(runtime, binding, observation, free_gpus):
    """Replay the completed GPU observation without claiming the Task under test."""

    def observe(*args, lane, admission_role, **kwargs):
        if lane == "gpu" and admission_role == "primary":
            return {binding.project_id: observation}
        return {}

    replay = MachineRuntime(runtime.root.with_name(runtime.root.name + "-replay"))
    initialize_machine(replay, binding.machine_name, agent_mode="daemon")
    with attached_project_io_executor(replay):
        controller = dispatch_loop._project_io_controller(replay)
        with (
            patch.object(controller, "advance_scheduler_observations", side_effect=observe),
            patch.object(controller, "advance_scheduler_claims", return_value={}) as claims,
            patch.object(controller, "issue_borrow_admission", return_value=None),
        ):
            dispatch_loop.dispatch_machine_cycle_locked(
                replay, available_gpus=free_gpus, supervise=False, publish_snapshots=False
            )
    (primary,) = [
        call.kwargs
        for call in claims.call_args_list
        if call.kwargs["lane"] == "gpu" and call.kwargs["admission_role"] == "primary"
    ]
    assert primary["observations"] == (
        {binding.project_id: observation} if observation["outcome"] == "candidate" else {}
    )
    return replay.last_cycle_training


def _assert_borrow_blocked(controller, bindings, revision, capacity, expected):
    deadline = time.monotonic() + 5.0
    visible = len(capacity["visible_gpus"])
    consume = controller.executor.consume
    demands = []

    def record_probe(request_id, request):
        result = consume(request_id, request)
        if request.operation_kind == "scheduler_primary_probe" and result and result.status == "completed":
            demands.append(result.evidence["demand"])
        return result

    with patch.object(controller.executor, "consume", record_probe):
        while time.monotonic() < deadline:
            with controller.admission_turn():
                assert (
                    controller.issue_borrow_admission(
                        bindings,
                        revision,
                        lane="gpu",
                        visible_capacity=visible,
                        free_capacity=visible - len(capacity["reserved_gpus"]),
                        capacity_evidence=capacity,
                    )
                    is None
                )
            if demands and demands[-1] != "unresolved":
                assert demands[-1] == expected
                assert not controller._primary_rounds["gpu"].scanned
                return
            time.sleep(0.02)
    raise AssertionError(f"Primary demand probe did not complete: {demands}")


def _claim_via_scheduler_op(
    cfg: RootConfig,
    rt: MachineRuntime,
    task: TaskRecord,
    *,
    project_id: str,
    reg_gen: str,
    registry_revision: int,
    gpu_ids: tuple[int, ...],
    kind: str,
    gather_id: str | None = None,
    gather_generation: int | None = None,
    group_gpu_limit: int | None = None,
    admission_role: str = "primary",
) -> ProjectIOResult:
    request_id = uuid.uuid4().hex
    attempt_num = int(task.attempt_control["next_attempt_number"])
    attempt_id = f"{task.task_id}-attempt-{attempt_num}"
    token = int(task.claim_control["fencing_epoch"]) + 1
    res_id = uuid.uuid4().hex[:16]
    acq_id = uuid.uuid4().hex[:16]
    epoch_path = rt.paths["project_io_epoch"]
    if epoch_path.exists():
        epoch = str(read_json(epoch_path)["project_io_epoch"]["executor_epoch"])
    else:
        epoch = "a" * 32
        atomic_replace(
            epoch_path,
            ProjectIOEpoch(
                protocol_version=PROJECT_IO_PROTOCOL_VERSION,
                runtime_id=rt.instance_id,
                executor_epoch=epoch,
                active=True,
                completion_sequence=0,
                created_at=utc_now(),
            ).to_dict(),
        )
    group_revision: int | None = None
    group_dispatch_epoch: int | None = None
    group_worker_set_epoch: int | None = None
    worker_state_epoch: int | None = None
    if task.group_name is not None:
        group_full = read_json(group_path(cfg.shared_root, task.group_name))
        group_doc = group_full["group"]
        group_revision = int(group_full["meta"]["revision"])
        group_dispatch_epoch = int(group_doc["dispatch_epoch"])
        group_worker_set_epoch = int(group_doc["worker_set_epoch"])
        worker_state_epoch = int(group_doc["worker_set"][cfg.machine_name]["state_epoch"])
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
        "group_name": task.group_name,
        "group_dispatch_epoch": group_dispatch_epoch,
        "group_worker_set_epoch": group_worker_set_epoch,
        "worker_state_epoch": worker_state_epoch,
        "worker_scheduling_role": admission_role if task.group_name else None,
        "gpu_limit_gpus": group_gpu_limit,
        "admitted_as_borrow": admission_role == "borrow",
    }
    candidate: dict[str, Any] = {
        "scheduling_model": "ranked_queue_v1",
        "kind": kind,
        "task_id": task.task_id,
        "task_revision": int(task.meta["revision"]),
        "ready_generation": int(task.ready_generation),
        "queue_rank": int(task.queue_rank or 0),
        "lane": "gpu",
        "admission_role": admission_role,
        "requested_gpus": int(task.spec.requested_gpus or 0),
        "requested_cpus": 0,
        "group_name": task.group_name,
        "attempt_number": attempt_num,
        "attempt_id": attempt_id,
        "fencing_token": token,
    }
    if group_gpu_limit is not None:
        candidate["gpu_limit_gpus"] = group_gpu_limit
    if task.group_name is not None:
        candidate["group_revision"] = group_revision
        candidate["group_dispatch_epoch"] = group_dispatch_epoch
        candidate["group_worker_set_epoch"] = group_worker_set_epoch
        candidate["worker_state_epoch"] = worker_state_epoch
        candidate["worker_scheduling_role"] = admission_role
    if kind == "ready_v3_bucket_entry":
        candidate["bucket_key"] = bucket_address_for_task(task).bucket_key
        candidate["bucket_revision"] = 0
    elif kind == "active_gather_target":
        candidate["gather_id"] = gather_id
        candidate["gather_generation"] = gather_generation
    raw_req = {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": rt.instance_id,
        "executor_epoch": epoch,
        "request_id": request_id,
        "operation_kind": "scheduler_claim",
        "project_id": project_id,
        "canonical_shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "registry_revision": registry_revision,
        "source_revisions": {"ready_v3_index": 0},
        "provisional_offer_id": res_id,
        "prepared_at": utc_now(),
        "parameters": {
            "machine_name": cfg.machine_name,
            "lane": "gpu",
            "admission_role": admission_role,
            "candidate": candidate,
            "offer": offer,
        },
    }
    req = ProjectIORequest.from_dict(json.loads(json.dumps({"project_io_request": raw_req})))
    ev = _scheduler_claim_op(req, rt.root, rt.paths, MutationFence(request=req, runtime_root=rt.root, paths=rt.paths))
    return ProjectIOResult.from_dict(
        json.loads(
            json.dumps(
                ProjectIOResult(
                    request=req,
                    status="completed",
                    reason_code=None,
                    completed_at=utc_now(),
                    evidence=ev,
                ).to_dict()
            )
        )
    )


def test_gather_e2e_capacity_matrix_and_external_vram_suspension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise Matrix A (4G/8G capacity, multi-Project, CPU lane, external_vram skip-busy) end-to-end."""
    rt_g1, _exec_g1, ctrl_g1 = _setup_machine(tmp_path, "m-g1", "g1")
    rt_peer = MachineRuntime(tmp_path / "m-peer")
    initialize_machine(rt_peer, "g2", agent_mode="daemon")
    cfg_other = init_shared_root((tmp_path / "p_other" / ".qexp").resolve(), "g1", runtime_root=rt_g1.root)
    cfg_gather = init_shared_root((tmp_path / "p_gather" / ".qexp").resolve(), "g1", runtime_root=rt_g1.root)
    activate_ranked_queue(cfg_other)
    activate_ranked_queue(cfg_gather)

    b_other = rt_g1.add_binding(cfg_other.shared_root, "g1")
    b_gather = rt_g1.add_binding(cfg_gather.shared_root, "g1")
    rt_peer.add_binding(cfg_gather.shared_root, "g2")
    rev_g1, bindings_g1 = rt_g1.load_registry()
    _advance_until_validated(ctrl_g1, bindings_g1, rev_g1)
    _observe_working_set_activation(rt_g1, ctrl_g1, bindings_g1, rev_g1)

    # Case 1: 4G Gather on 4G host with 2 GPUs reserved by another Project (U=2) -> blocks 2G competitor.
    _publish_machine_state(
        cfg_gather,
        rt_g1,
        "g1",
        b_gather.project_id,
        b_gather.registration_generation,
        visible=(0, 1, 2, 3),
        reserved=(0, 1),
    )
    res_other_2g = reserve(
        rt_g1.root,
        "other-2g",
        [0, 1],
        project_id=b_other.project_id,
        shared_root=str(cfg_other.shared_root),
        machine_name="g1",
    )

    comp_2g = submit(
        cfg_gather,
        ["echo", "comp-2g"],
        name="comp-2g",
        requested_gpus=2,
        placement={"mode": "machines", "machines": ["g1"]},
    )
    target_4g = submit(
        cfg_gather,
        ["echo", "target-4g"],
        name="target-4g",
        requested_gpus=4,
        placement={"mode": "machines", "machines": ["g1"]},
    )
    cpu_task = submit(
        cfg_gather,
        ["echo", "cpu"],
        name="cpu-task",
        requested_gpus=0,
        requested_cpus=1,
        placement={"mode": "machines", "machines": ["g1"]},
    )

    code, out, err = _run_cli(
        ["task", "gather", target_4g.task_id, "--worker", "g1", "-p", str(cfg_gather.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt_g1.root,
        project_root=cfg_gather.project_root,
    )
    assert code == 0, err
    gather_payload = json.loads(out)
    gather_id = gather_payload["accepted"][0]["gather_id"]
    gather_gen = gather_payload["accepted"][0]["generation"]

    cap_4g_2u = {
        "visible_gpus": [0, 1, 2, 3],
        "draining_gpus": [],
        "external_busy_gpus": [],
        "reserved_gpus": [0, 1],
        "external_vram_policy": "ignore",
        "capacity_known": True,
    }
    obs_gpu_accum = _observe_once(
        rt_g1, ctrl_g1, b_gather, rev_g1, lane="gpu", free_capacity=2, capacity_evidence=cap_4g_2u
    )
    assert obs_gpu_accum["outcome"] == "none"

    # CPU-only task remains unblocked while GPU Gather is accumulating.
    obs_cpu = _observe_once(rt_g1, ctrl_g1, b_gather, rev_g1, lane="cpu", free_capacity=4)
    assert obs_cpu["outcome"] == "candidate"
    assert obs_cpu["candidate"]["task_id"] == cpu_task.task_id

    # Authoritative claim on 2G competitor fails closed with held_by_gather.
    claim_comp = _claim_via_scheduler_op(
        cfg_gather,
        rt_g1,
        load_task(cfg_gather, comp_2g.task_id),
        project_id=b_gather.project_id,
        reg_gen=b_gather.registration_generation,
        registry_revision=rev_g1,
        gpu_ids=(2, 3),
        kind="ready_v3_bucket_entry",
    )
    assert claim_comp.evidence["outcome"] == "no_claim"
    assert claim_comp.evidence["reason"] == "held_by_gather"

    # `qexp queue --json` and `qexp why --json` reflect held_by_gather and gather_accumulating.
    q_code, q_out, q_err = _run_cli(
        ["queue", "-p", str(cfg_gather.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt_g1.root,
        project_root=cfg_gather.project_root,
    )
    assert q_code == 0, q_err
    q_json = json.loads(q_out)
    m_g1 = {m["machine_name"]: m for m in q_json["machines"]}["g1"]
    assert m_g1["gather"]["task_id"] == target_4g.task_id
    assert m_g1["gather"]["state"] == "accumulating"
    cands_q = {c["task_id"]: c for c in m_g1["waiting_candidates"]}
    assert cands_q[comp_2g.task_id]["reason"] == "held_by_gather"
    assert cands_q[comp_2g.task_id]["held_by_task_id"] == target_4g.task_id

    w_code, w_out, w_err = _run_cli(
        ["why", target_4g.task_id, "-p", str(cfg_gather.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt_peer.root,
        project_root=cfg_gather.project_root,
    )
    assert w_code == 0, w_err
    assert json.loads(w_out)["gather_diagnostics"]["status"] == "gather_accumulating"

    # External VRAM skip-busy suspension: 8 GPUs visible, 5 excluded (C_ext = 3 < 4, U = 3) -> 2G competitor fits!
    release(rt_g1.root, res_other_2g["reservation"]["reservation_id"])
    _publish_machine_state(
        cfg_gather,
        rt_g1,
        "g1",
        b_gather.project_id,
        b_gather.registration_generation,
        visible=tuple(range(8)),
        reserved=(),
        external_busy=(3, 4, 5, 6, 7),
        external_vram_policy="skip-busy",
    )
    cap_ext_susp = {
        "visible_gpus": list(range(8)),
        "draining_gpus": [],
        "external_busy_gpus": [3, 4, 5, 6, 7],
        "reserved_gpus": [],
        "external_vram_policy": "skip-busy",
        "capacity_known": True,
    }
    obs_ext = _observe_once(
        rt_g1, ctrl_g1, b_gather, rev_g1, lane="gpu", free_capacity=3, capacity_evidence=cap_ext_susp
    )
    assert obs_ext["outcome"] == "candidate"
    assert obs_ext["candidate"]["task_id"] == comp_2g.task_id

    # Clear external VRAM busy on 8G host, p_other holds 4 GPUs (U=4) -> 2G competitor blocked (4-2<4), target_4g selected first!
    # Use a fresh controller view to reflect the updated capacity after external VRAM cleared.
    ctrl_g1_u4 = ProjectIOController(rt_g1, _exec_g1)
    _advance_until_validated(ctrl_g1_u4, bindings_g1, rev_g1)
    res_other_4g = reserve(
        rt_g1.root,
        "other-4g",
        [0, 1, 2, 3],
        project_id=b_other.project_id,
        shared_root=str(cfg_other.shared_root),
        machine_name="g1",
    )
    _publish_machine_state(
        cfg_gather,
        rt_g1,
        "g1",
        b_gather.project_id,
        b_gather.registration_generation,
        visible=tuple(range(8)),
        reserved=(0, 1, 2, 3),
        external_busy=(),
        external_vram_policy="ignore",
    )
    cap_8g_4u = {
        "visible_gpus": list(range(8)),
        "draining_gpus": [],
        "external_busy_gpus": [],
        "reserved_gpus": [0, 1, 2, 3],
        "external_vram_policy": "ignore",
        "capacity_known": True,
    }
    obs_target_first = _observe_once(
        rt_g1, ctrl_g1_u4, b_gather, rev_g1, lane="gpu", free_capacity=4, capacity_evidence=cap_8g_4u
    )
    assert obs_target_first["outcome"] == "candidate"
    assert obs_target_first["candidate"]["task_id"] == target_4g.task_id
    assert obs_target_first["candidate"]["kind"] == "active_gather_target"

    # Authoritative claim of comp_2g at U=4 is still blocked (4-2<4).
    claim_comp_u4 = _claim_via_scheduler_op(
        cfg_gather,
        rt_g1,
        load_task(cfg_gather, comp_2g.task_id),
        project_id=b_gather.project_id,
        reg_gen=b_gather.registration_generation,
        registry_revision=rev_g1,
        gpu_ids=(4, 5),
        kind="ready_v3_bucket_entry",
    )
    assert claim_comp_u4.evidence["outcome"] == "no_claim"
    assert claim_comp_u4.evidence["reason"] == "held_by_gather"

    # Release p_other's 4 GPUs (8G host, U=8) -> 4G surplus (comp_4g) is permitted while target_4g is active (8-4>=4).
    release(rt_g1.root, res_other_4g["reservation"]["reservation_id"])
    _publish_machine_state(
        cfg_gather,
        rt_g1,
        "g1",
        b_gather.project_id,
        b_gather.registration_generation,
        visible=tuple(range(8)),
        reserved=(),
    )
    surplus_4g = submit(
        cfg_gather,
        ["echo", "surplus-4g"],
        name="surplus-4g",
        requested_gpus=4,
        placement={"mode": "machines", "machines": ["g1"]},
    )
    claim_surplus = _claim_via_scheduler_op(
        cfg_gather,
        rt_g1,
        load_task(cfg_gather, surplus_4g.task_id),
        project_id=b_gather.project_id,
        reg_gen=b_gather.registration_generation,
        registry_revision=rev_g1,
        gpu_ids=(4, 5, 6, 7),
        kind="ready_v3_bucket_entry",
    )
    assert claim_surplus.evidence["outcome"] == "claimed"

    # Now target_4g cannot bypass active_gather_target via ready_v3_bucket_entry, and succeeds via active_gather_target.
    claim_wrong_kind = _claim_via_scheduler_op(
        cfg_gather,
        rt_g1,
        load_task(cfg_gather, target_4g.task_id),
        project_id=b_gather.project_id,
        reg_gen=b_gather.registration_generation,
        registry_revision=rev_g1,
        gpu_ids=(0, 1, 2, 3),
        kind="ready_v3_bucket_entry",
    )
    assert claim_wrong_kind.evidence["outcome"] == "no_claim"
    assert claim_wrong_kind.evidence["reason"] == "gather_changed"

    claim_target = _claim_via_scheduler_op(
        cfg_gather,
        rt_g1,
        load_task(cfg_gather, target_4g.task_id),
        project_id=b_gather.project_id,
        reg_gen=b_gather.registration_generation,
        registry_revision=rev_g1,
        gpu_ids=(0, 1, 2, 3),
        kind="active_gather_target",
        gather_id=gather_id,
        gather_generation=gather_gen,
    )
    assert claim_target.evidence["outcome"] == "claimed"
    assert load_task(cfg_gather, target_4g.task_id).state["projection"] == "running"
    assert load_task(cfg_gather, target_4g.task_id).gather_state is None
    assert read_gather_slot(cfg_gather.shared_root, "g1") is None


def test_gather_e2e_worker_group_quota_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise Matrix B: per-Worker Group quota drain, A+w+W<=L surplus, and remote g2 independence."""
    rt_g1, _exec_g1, ctrl_g1 = _setup_machine(tmp_path, "m-g1", "g1")
    rt_g2, _exec_g2, ctrl_g2 = _setup_machine(tmp_path, "m-g2", "g2")

    cfg = init_shared_root((tmp_path / "p_quota" / ".qexp").resolve(), "g1", runtime_root=rt_g1.root)
    init_shared_root(cfg.shared_root, "g2", runtime_root=rt_g2.root)
    activate_ranked_queue(cfg)

    b_g1 = rt_g1.add_binding(cfg.shared_root, "g1")
    b_g2 = rt_g2.add_binding(cfg.shared_root, "g2")
    rev_g1, bindings_g1 = rt_g1.load_registry()
    rev_g2, bindings_g2 = rt_g2.load_registry()
    _advance_until_validated(ctrl_g1, bindings_g1, rev_g1)
    _observe_working_set_activation(rt_g1, ctrl_g1, bindings_g1, rev_g1)
    _advance_until_validated(ctrl_g2, bindings_g2, rev_g2)
    _observe_working_set_activation(rt_g2, ctrl_g2, bindings_g2, rev_g2)

    _publish_machine_state(
        cfg, rt_g1, "g1", b_g1.project_id, b_g1.registration_generation, visible=tuple(range(8)), reserved=()
    )
    _publish_machine_state(
        cfg, rt_g2, "g2", b_g2.project_id, b_g2.registration_generation, visible=(0, 1, 2, 3), reserved=()
    )

    create_group(cfg, "alpha", workers=["g1", "g2"])
    change_worker(cfg, "alpha", "g1", "set", gpu_limit_gpus=4, has_gpu_limit=True)
    create_group(cfg, "beta", workers=["g1"])

    # 1. W=4 <= L=4 with A=2 (A+W > L): local quota drain blocks same-Group 1G and borrow,
    #    allows other-Group beta 2G when U - w = 6 - 2 >= 4.
    t_gather = submit(cfg, ["echo", "t-alpha"], name="t-alpha", group="alpha", requested_gpus=4)
    s_alpha = submit(cfg, ["echo", "s-alpha"], name="s-alpha", group="alpha", requested_gpus=1)
    s_beta_2g = submit(cfg, ["echo", "s-beta-2g"], name="s-beta-2g", group="beta", requested_gpus=2)

    code, out, err = _run_cli(
        ["task", "gather", t_gather.task_id, "--worker", "g1", "-p", str(cfg.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt_g1.root,
        project_root=cfg.project_root,
    )
    assert code == 0, err
    assert json.loads(out)["accepted"][0]["task_id"] == t_gather.task_id

    cap_6u = {
        "visible_gpus": list(range(8)),
        "draining_gpus": [],
        "external_busy_gpus": [],
        "reserved_gpus": [0, 1],
        "external_vram_policy": "ignore",
        "capacity_known": True,
    }
    obs_drain = _observe_once(
        rt_g1,
        ctrl_g1,
        b_g1,
        rev_g1,
        lane="gpu",
        free_capacity=6,
        group_gpu_usage={b_g1.project_id: {"alpha": 2}},
        capacity_evidence=cap_6u,
    )
    assert obs_drain["outcome"] == "candidate"
    assert obs_drain["candidate"]["task_id"] == s_beta_2g.task_id
    assert s_alpha.task_id != obs_drain["candidate"]["task_id"]

    # The other Group supplies real work during the drain. Borrow remains blocked.
    _assert_borrow_blocked(ctrl_g1, bindings_g1, rev_g1, cap_6u, "runnable_now")
    assert _training_from_observation(rt_g1, b_g1, obs_drain, list(range(2, 8))) == "busy"

    # 2. Remote g2 usage (A_g2 = 4) does not affect g1's Worker limit (L=4, A_g1=0 -> t_gather runnable on g1!).
    _exec_g1.shutdown()
    exec_g1_remote = ProjectIOExecutor(rt_g1)
    exec_g1_remote.begin_epoch()
    ctrl_g1_remote = ProjectIOController(rt_g1, exec_g1_remote)
    _advance_until_validated(ctrl_g1_remote, bindings_g1, rev_g1)
    _observe_working_set_activation(rt_g1, ctrl_g1_remote, bindings_g1, rev_g1)
    _publish_machine_state(
        cfg, rt_g1, "g1", b_g1.project_id, b_g1.registration_generation, visible=tuple(range(8)), reserved=()
    )
    cap_8u = {
        "visible_gpus": list(range(8)),
        "draining_gpus": [],
        "external_busy_gpus": [],
        "reserved_gpus": [],
        "external_vram_policy": "ignore",
        "capacity_known": True,
    }
    obs_remote_irrelevant = _observe_once(
        rt_g1,
        ctrl_g1_remote,
        b_g1,
        rev_g1,
        lane="gpu",
        free_capacity=8,
        group_gpu_usage={b_g1.project_id: {"alpha": 0}},
        capacity_evidence=cap_8u,
    )
    assert obs_remote_irrelevant["outcome"] == "candidate"
    assert obs_remote_irrelevant["candidate"]["task_id"] == t_gather.task_id
    assert obs_remote_irrelevant["candidate"]["kind"] == "active_gather_target"

    # 3. Same-Group surplus obeys A + w + W <= L: raise L=8, A=2, W=4, U=6.
    #    s_alpha_2g (2+2+4=8<=8) is allowed; s_alpha_3g (2+3+4=9>8) is rejected by group_gpu_limit.
    change_worker(cfg, "alpha", "g1", "set", gpu_limit_gpus=8, has_gpu_limit=True)
    _publish_machine_state(
        cfg, rt_g1, "g1", b_g1.project_id, b_g1.registration_generation, visible=tuple(range(8)), reserved=(0, 1)
    )
    s_alpha_3g = submit(cfg, ["echo", "s-alpha-3g"], name="s-alpha-3g", group="alpha", requested_gpus=3)
    s_alpha_2g = submit(cfg, ["echo", "s-alpha-2g"], name="s-alpha-2g", group="alpha", requested_gpus=2)

    claim_3g = _claim_via_scheduler_op(
        cfg,
        rt_g1,
        load_task(cfg, s_alpha_3g.task_id),
        project_id=b_g1.project_id,
        reg_gen=b_g1.registration_generation,
        registry_revision=rev_g1,
        gpu_ids=(2, 3, 4),
        kind="ready_v3_bucket_entry",
        group_gpu_limit=8,
    )
    # Authoritative claim rejects s_alpha_3g because U - w = 6 - 3 = 3 < W = 4 (held_by_gather)
    assert claim_3g.evidence["outcome"] == "no_claim"
    assert claim_3g.evidence["reason"] in {"held_by_gather", "group_gpu_limit"}

    claim_2g = _claim_via_scheduler_op(
        cfg,
        rt_g1,
        load_task(cfg, s_alpha_2g.task_id),
        project_id=b_g1.project_id,
        reg_gen=b_g1.registration_generation,
        registry_revision=rev_g1,
        gpu_ids=(2, 3),
        kind="ready_v3_bucket_entry",
        group_gpu_limit=8,
    )
    assert claim_2g.evidence["outcome"] == "claimed", claim_2g.evidence


def test_gather_e2e_non_destructive_overlay_borrow_and_idle_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify pooled [g1, g2] non-destructive Gather, borrow/Idle Job isolation, and ungather restoration."""
    rt_g1, _exec_g1, ctrl_g1 = _setup_machine(tmp_path, "m-g1", "g1")
    rt_g2, _exec_g2, ctrl_g2 = _setup_machine(tmp_path, "m-g2", "g2")

    cfg = init_shared_root((tmp_path / "p_pool" / ".qexp").resolve(), "g1", runtime_root=rt_g1.root)
    init_shared_root(cfg.shared_root, "g2", runtime_root=rt_g2.root)
    activate_ranked_queue(cfg)

    b_g1 = rt_g1.add_binding(cfg.shared_root, "g1")
    b_g2 = rt_g2.add_binding(cfg.shared_root, "g2")
    rev_g1, bindings_g1 = rt_g1.load_registry()
    rev_g2, bindings_g2 = rt_g2.load_registry()
    _advance_until_validated(ctrl_g1, bindings_g1, rev_g1)
    _observe_working_set_activation(rt_g1, ctrl_g1, bindings_g1, rev_g1)
    _advance_until_validated(ctrl_g2, bindings_g2, rev_g2)
    _observe_working_set_activation(rt_g2, ctrl_g2, bindings_g2, rev_g2)

    _publish_machine_state(
        cfg, rt_g1, "g1", b_g1.project_id, b_g1.registration_generation, visible=(0, 1, 2, 3), reserved=(0, 1)
    )
    _publish_machine_state(
        cfg, rt_g2, "g2", b_g2.project_id, b_g2.registration_generation, visible=(0, 1, 2, 3), reserved=()
    )

    pooled = submit(
        cfg,
        ["echo", "pooled-4g"],
        name="pooled-4g",
        requested_gpus=4,
        placement={"mode": "machines", "machines": ["g1", "g2"]},
    )
    orig_placement = dict(load_task(cfg, pooled.task_id).placement)
    orig_rank = load_task(cfg, pooled.task_id).queue_rank

    code, _out, err = _run_cli(
        ["task", "gather", pooled.task_id, "--worker", "g1", "-p", str(cfg.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt_g1.root,
        project_root=cfg.project_root,
    )
    assert code == 0, err

    # Placement and queue_rank are preserved non-destructively.
    gathered_rec = load_task(cfg, pooled.task_id)
    assert gathered_rec.placement == orig_placement
    assert gathered_rec.queue_rank == orig_rank

    # g2 (non-target) skips pooled, stays quiet, and rejects direct claim with gather_non_target.
    cap_g2 = {
        "visible_gpus": [0, 1, 2, 3],
        "draining_gpus": [],
        "external_busy_gpus": [],
        "reserved_gpus": [],
        "external_vram_policy": "ignore",
        "capacity_known": True,
    }
    obs_g2 = _observe_once(rt_g2, ctrl_g2, b_g2, rev_g2, lane="gpu", free_capacity=4, capacity_evidence=cap_g2)
    assert obs_g2["outcome"] == "none"

    assert _training_from_observation(rt_g2, b_g2, obs_g2, [0, 1, 2, 3]) == "quiet"

    # The target still blocks borrow while gathering, without a local candidate.
    cap_g1 = {**cap_g2, "reserved_gpus": [0, 1]}
    obs_g1 = _observe_once(rt_g1, ctrl_g1, b_g1, rev_g1, lane="gpu", free_capacity=2, capacity_evidence=cap_g1)
    assert obs_g1["outcome"] == "none"
    _assert_borrow_blocked(ctrl_g1, bindings_g1, rev_g1, cap_g1, "waiting_for_aggregation")
    assert _training_from_observation(rt_g1, b_g1, obs_g1, [2, 3]) == "quiet"

    cfg_g2 = RootConfig.from_canonical_paths(
        cfg.shared_root, cfg.project_root, "g2", rt_g2.project_paths(b_g2.project_id)["root"]
    )
    claim_g2_blocked = _claim_via_scheduler_op(
        cfg_g2,
        rt_g2,
        gathered_rec,
        project_id=b_g2.project_id,
        reg_gen=b_g2.registration_generation,
        registry_revision=rev_g2,
        gpu_ids=(0, 1, 2, 3),
        kind="ready_v3_bucket_entry",
    )
    assert claim_g2_blocked.evidence["outcome"] == "no_claim"
    assert claim_g2_blocked.evidence["reason"] == "gather_non_target"

    # `qexp task ungather` restores [g1, g2] eligibility immediately without editing placement.
    ug_code, _ug_out, ug_err = _run_cli(
        ["task", "ungather", pooled.task_id, "-p", str(cfg.project_root), "--json"],
        monkeypatch,
        capsys,
        runtime_root=rt_g1.root,
        project_root=cfg.project_root,
    )
    assert ug_code == 0, ug_err
    restored = load_task(cfg, pooled.task_id)
    assert restored.gather_state is None
    assert restored.placement == orig_placement
    assert restored.queue_rank == orig_rank

    obs_g2_after = _observe_once(rt_g2, ctrl_g2, b_g2, rev_g2, lane="gpu", free_capacity=4, capacity_evidence=cap_g2)
    assert obs_g2_after["outcome"] == "candidate"
    assert obs_g2_after["candidate"]["task_id"] == pooled.task_id

    claim_g2_ok = _claim_via_scheduler_op(
        cfg_g2,
        rt_g2,
        restored,
        project_id=b_g2.project_id,
        reg_gen=b_g2.registration_generation,
        registry_revision=rev_g2,
        gpu_ids=(0, 1, 2, 3),
        kind="ready_v3_bucket_entry",
    )
    assert claim_g2_ok.evidence["outcome"] == "claimed"
    assert load_task(cfg, pooled.task_id).state["projection"] == "running"
