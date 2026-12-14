"""Integration tests for Gather-aware ProjectIO handlers, wire serialization, and DEV-07 bounded continuations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.project_io.handlers import scheduler_ops
from qqtools.plugins.qexp.agent.project_io.protocol.queue_adapter import (
    freeze_mapping,
    selection_result_to_project_io_result,
    unfreeze_mapping,
)
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_MAX_RECORD_BYTES,
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import RankedV1QueueProvider
from qqtools.plugins.qexp.runtime.admission_contexts import ProjectReadContext
from qqtools.plugins.qexp.runtime.gather import (
    GatherSlotRecord,
    allocate_gather_generation,
    new_gather_id,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.paths import group_path
from qqtools.plugins.qexp.runtime.project_format import project_id as compute_project_id
from qqtools.plugins.qexp.runtime.queue_contracts import MachineView, Selected, SelectionContext
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex
from qqtools.plugins.qexp.runtime.records import new_group, new_worker_member, utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import set_gather_overlay
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.runtime.work_budget import SliceBudget, WorkBudgetPolicy

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


def _make_project(tmp_path: Path, machine: str = "g1") -> RootConfig:
    project_root = (tmp_path / "proj").resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    cfg = init_shared_root(project_root / ".qexp", machine, runtime_root=(tmp_path / "rt").resolve())
    init_shared_root(project_root / ".qexp", "g2", runtime_root=(tmp_path / "rt_g2").resolve())
    return cfg


def _arm_gather(cfg: RootConfig, task_id: str, machine: str = "g1") -> GatherSlotRecord:
    task = load_task(cfg, task_id)
    prev = load_task(cfg, task_id)
    gen = allocate_gather_generation(cfg.shared_root, machine)
    gid = new_gather_id()
    slot = GatherSlotRecord(
        schema_version=1,
        state="active",
        project_id=compute_project_id(cfg.shared_root),
        machine_name=machine,
        registration_generation="reg-1",
        task_id=task.task_id,
        group_name=task.group_name,
        requested_gpus=task.spec.requested_gpus,
        gather_id=gid,
        generation=gen,
        created_at=utc_now(),
        created_by_machine=machine,
    )
    write_gather_slot(cfg.shared_root, slot)
    set_gather_overlay(task, slot.to_overlay(), bump_ready_generation=True)
    save_task(cfg, task)
    ReadyIndex(cfg).publish_locked(previous_task=prev, current_task=task)
    return slot


def _make_request(
    cfg: RootConfig,
    *,
    op_kind: str,
    params: dict[str, Any],
    req_id: str,
    provisional_offer_id: str | None = None,
) -> ProjectIORequest:
    raw = {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": "a" * 64,
        "executor_epoch": "b" * 32,
        "request_id": req_id,
        "operation_kind": op_kind,
        "project_id": compute_project_id(cfg.shared_root),
        "canonical_shared_root": str(cfg.shared_root),
        "registration_generation": "reg-1",
        "registry_revision": 0,
        "source_revisions": {},
        "provisional_offer_id": provisional_offer_id,
        "prepared_at": "2026-12-14T00:00:00Z",
        "parameters": params,
    }
    return ProjectIORequest.from_dict({"project_io_request": json.loads(json.dumps(raw))})


def _roundtrip_result(request: ProjectIORequest, evidence: dict[str, Any]) -> ProjectIOResult:
    res_obj = ProjectIOResult(
        request=request,
        status="completed",
        reason_code=None,
        completed_at="2026-12-14T00:00:01Z",
        evidence=evidence,
    )
    encoded = json.dumps(res_obj.to_dict()).encode("utf-8")
    assert len(encoded) <= PROJECT_IO_MAX_RECORD_BYTES
    res = ProjectIOResult.from_dict(json.loads(encoded.decode("utf-8")))
    frozen = freeze_mapping(res.to_dict())
    assert frozen["project_io_result"]["status"] == "completed"
    return res


def test_project_io_gather_non_target_conservative_fallback_and_active_gather_roundtrip(tmp_path: Path) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    runtime_root = tmp_path / "rt_io"
    runtime_root.mkdir()

    small_task, wide_task = submit_specs(
        cfg,
        [
            {
                "command": ["echo", "small"],
                "working_directory": str(cfg.project_root),
                "requested_gpus": 1,
                "placement": {"mode": "machines", "machines": ["g1", "g2"]},
            },
            {"command": ["echo", "wide"], "working_directory": str(cfg.project_root), "requested_gpus": 4},
        ],
    )
    slot = _arm_gather(cfg, wide_task.task_id, machine="g1")

    # 1) Non-target peer g2 through real ProjectIORequest -> scheduler_ops -> ProjectIOResult round-trip.
    obs_g2 = _make_request(
        cfg,
        op_kind="scheduler_observe",
        params={"machine_name": "g2", "lane": "gpu", "admission_role": "primary", "free_capacity": 4},
        req_id="1" * 32,
    )
    ev_g2 = scheduler_ops._scheduler_observe(obs_g2, runtime_root)
    res_g2 = _roundtrip_result(obs_g2, ev_g2)
    assert res_g2.evidence["outcome"] == "candidate"
    assert res_g2.evidence["candidate"]["task_id"] == small_task.task_id
    assert res_g2.evidence["candidate"]["kind"] == "ready_v3_bucket_entry"

    # 2) Target machine g1 omitting visible_gpus in ProjectIORequest falls back conservatively (no fabricated capacity).
    obs_g1 = _make_request(
        cfg,
        op_kind="scheduler_observe",
        params={"machine_name": "g1", "lane": "gpu", "admission_role": "primary", "free_capacity": 4},
        req_id="2" * 32,
    )
    ev_g1 = scheduler_ops._scheduler_observe(obs_g1, runtime_root)
    res_g1 = _roundtrip_result(obs_g1, ev_g1)
    assert res_g1.evidence["outcome"] == "none"
    assert res_g1.evidence["reason"] == "candidate_unresolved"

    cap_digest = hashlib.sha256(b"cap").hexdigest()
    pd_g1 = _make_request(
        cfg,
        op_kind="scheduler_primary_probe",
        params={
            "machine_name": "g1",
            "lane": "gpu",
            "round_id": "a" * 32,
            "phase": "scan",
            "capacity_digest": cap_digest,
            "visible_capacity": 4,
            "free_capacity": 4,
            "group_gpu_usage": {},
            "probe_state": None,
        },
        req_id="3" * 32,
    )
    ev_pd = scheduler_ops._scheduler_primary_probe(pd_g1, runtime_root)
    res_pd = _roundtrip_result(pd_g1, ev_pd)
    assert res_pd.evidence["demand"] == "unresolved"

    q_g1 = _make_request(
        cfg,
        op_kind="idle_job_probe",
        params={
            "machine_name": "g1",
            "gpu_capacity": 4,
            "cpu_capacity": 0,
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
        },
        req_id="4" * 32,
    )
    ev_q = scheduler_ops._scheduler_quiescence_probe(q_g1, runtime_root)
    res_q = _roundtrip_result(q_g1, ev_q)
    assert res_q.evidence["state"] == "pending"

    # 3) Provider -> selection_result_to_project_io_result -> ProjectIOResult JSON roundtrip for active_gather_target.
    provider = RankedV1QueueProvider()
    mv_g1 = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    sel = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="reg-1",
            free_capacity=4,
        ),
        mv_g1,
    )
    assert isinstance(sel.outcome, Selected)
    wrapped = selection_result_to_project_io_result(
        obs_g1,
        sel,
        completed_at="2026-12-14T00:00:01Z",
        source_revisions={"ready_v3_index": int((sel.witness or {}).get("index_revision", 0))},
    )
    reloaded = ProjectIOResult.from_dict(json.loads(json.dumps(wrapped.to_dict())))
    frozen = freeze_mapping(reloaded.to_dict())
    assert frozen["project_io_result"]["evidence"]["candidate"]["kind"] == "active_gather_target"
    assert frozen["project_io_result"]["evidence"]["candidate"]["gather_id"] == slot.gather_id
    assert frozen["project_io_result"]["evidence"]["candidate"]["gather_generation"] == slot.generation


def test_dev07_primary_and_quiescence_continuations_stay_bounded_across_many_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_project(tmp_path, machine="g1")
    runtime_root = tmp_path / "rt_dev07"
    runtime_root.mkdir()

    for idx in range(12):
        gname = f"grp_{idx:02d}"
        group = new_group(gname, cfg.machine_name)
        group["group"]["dispatch_state"] = "active"
        group["group"]["worker_set"] = {"g1": new_worker_member(scheduling_role="primary")}
        atomic_replace(group_path(cfg.shared_root, gname), group)
        submit_specs(
            cfg,
            [{"command": ["echo", gname], "working_directory": str(cfg.project_root), "requested_gpus": 4}],
            group_name=gname,
        )

    monkeypatch.setattr(
        scheduler_ops,
        "_probe_slice_budget",
        lambda: SliceBudget(policy=WorkBudgetPolicy(operation_hard_limit=6, record_hard_limit=2, initial_batch_size=2)),
    )

    cap_digest = hashlib.sha256(b"cap").hexdigest()
    pd_req = _make_request(
        cfg,
        op_kind="scheduler_primary_probe",
        params={
            "machine_name": "g1",
            "lane": "gpu",
            "round_id": "c" * 32,
            "phase": "scan",
            "capacity_digest": cap_digest,
            "visible_capacity": 1,
            "free_capacity": 1,
            "group_gpu_usage": {},
            "probe_state": None,
        },
        req_id="5" * 32,
    )
    ev_pd = scheduler_ops._scheduler_primary_probe(pd_req, runtime_root)
    res_pd = _roundtrip_result(pd_req, ev_pd)
    assert res_pd.evidence["demand"] == "unresolved"
    assert res_pd.evidence["probe_state"] is not None
    assert len(json.dumps(unfreeze_mapping(res_pd.evidence["probe_state"])).encode("utf-8")) <= 16384

    q_req = _make_request(
        cfg,
        op_kind="idle_job_probe",
        params={
            "machine_name": "g1",
            "gpu_capacity": 1,
            "cpu_capacity": 0,
            "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
        },
        req_id="6" * 32,
    )
    ev_q = scheduler_ops._scheduler_quiescence_probe(q_req, runtime_root)
    res_q = _roundtrip_result(q_req, ev_q)
    assert res_q.evidence["state"] == "pending"
    assert len(json.dumps(unfreeze_mapping(res_q.evidence["probe_state"])).encode("utf-8")) <= 16384


def test_f06_scheduler_verify_primary_emptiness_converges_single_large_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.runtime.group_discovery.activation import initialize_empty_group_service
    from qqtools.plugins.qexp.runtime.ready_v3 import capture_ready_v3_witness

    cfg = _make_project(tmp_path, machine="g1")
    initialize_empty_group_service(cfg)
    for idx in range(40):
        gname = f"grp-{idx:03d}"
        gdoc = new_group(gname, "g1")
        gdoc["group"]["dispatch_state"] = "active"
        gdoc["group"]["worker_set"] = {
            "g1": new_worker_member(scheduling_role="primary"),
            "g2": new_worker_member(scheduling_role="primary"),
        }
        atomic_replace(group_path(cfg.shared_root, gname), gdoc)
        submit_specs(
            cfg,
            [
                {
                    "command": ["echo", gname],
                    "working_directory": str(tmp_path),
                    "requested_gpus": 1,
                    "machine": "g2",
                }
            ],
            group_name=gname,
        )

    witness = capture_ready_v3_witness(cfg)
    assert witness is not None
    pid = compute_project_id(cfg.shared_root)

    monkeypatch.setattr(
        scheduler_ops,
        "_probe_slice_budget",
        lambda: SliceBudget(policy=WorkBudgetPolicy(record_hard_limit=8, operation_hard_limit=12)),
    )

    req = _make_request(
        cfg,
        op_kind="scheduler_verify_primary_emptiness",
        params={
            "lane": "gpu",
            "round_id": "c" * 32,
            "targets": [
                {
                    **witness,
                    "project_id": pid,
                    "shared_root": str(cfg.shared_root),
                    "machine_name": "g1",
                }
            ],
        },
        req_id="1" * 32,
    )
    out = scheduler_ops._scheduler_verify_primary_emptiness(req)
    assert out == {"verified_project_ids": [pid], "stale_project_ids": []}


def test_f10_historical_claim_request_translates_gather_rejection_to_gather_changed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib

    from qqtools.plugins.qexp.runtime import attempt_logs
    from qqtools.plugins.qexp.runtime.paths import machine_registration_path
    from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task

    cfg = _make_project(tmp_path, machine="g1")
    pid = compute_project_id(cfg.shared_root)
    atomic_replace(
        machine_registration_path(cfg.shared_root, "g1"),
        {
            "registration": {
                "version": 1,
                "project_id": pid,
                "shared_root": str(cfg.shared_root),
                "machine_name": "g1",
                "generation": "reg-1",
                "runtime_instance_id": "a" * 64,
                "runtime_root": str(cfg.runtime_root),
                "state": "eligible",
                "eligibility_expires_at": "2099-01-01T00:00:00Z",
                "recovery_prepared": True,
            }
        },
    )
    t_gather, t_comp = submit_specs(
        cfg,
        [
            {"command": ["echo", "gather"], "working_directory": str(tmp_path), "requested_gpus": 4, "machine": "g1"},
            {"command": ["echo", "comp"], "working_directory": str(tmp_path), "requested_gpus": 2, "machine": "g1"},
        ],
    )
    _arm_gather(cfg, t_gather.task_id, machine="g1")

    # Force claim candidate to target the 2-GPU competitor while 4-GPU Gather is active.
    comp_task = load_task(cfg, t_comp.task_id)
    candidate_payload = {
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "task_id": t_comp.task_id,
        "task_revision": int(comp_task.meta.get("revision", 0)),
        "attempt_number": 1,
        "attempt_id": f"{t_comp.task_id}-attempt-1",
        "fencing_token": 1,
        "lane": "gpu",
        "requested_gpus": 2,
        "requested_cpus": 0,
        "admission_role": "primary",
        "bucket_key": bucket_address_for_task(comp_task).bucket_key,
        "bucket_revision": 0,
        "queue_rank": t_comp.queue_rank,
        "ready_generation": comp_task.ready_generation,
        "group_name": None,
        "group_revision": None,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
    }
    offer_payload = {
        "offer_id": "d" * 16,
        "acquisition_id": "e" * 16,
        "reservation_id": "d" * 16,
        "executor_epoch": "b" * 32,
        "request_id": "2" * 32,
        "project_id": compute_project_id(cfg.shared_root),
        "shared_root": str(cfg.shared_root),
        "registration_generation": "reg-1",
        "task_id": t_comp.task_id,
        "attempt_id": f"{t_comp.task_id}-attempt-1",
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

    class _FakeFence:
        binding_checker: Any = None

        @staticmethod
        def check_epoch() -> None:
            return None

        @staticmethod
        def mark_substage(_substage: str) -> None:
            return None

        @staticmethod
        def require_current() -> None:
            return None

        @staticmethod
        def registration_cache_scope() -> Any:
            return contextlib.nullcontext()

    monkeypatch.setattr(scheduler_ops, "claim_binding_is_current", lambda *args, **kwargs: True)
    monkeypatch.setattr(attempt_logs, "log_admission_status", lambda _root: {"state": "ready"})

    base_params = {
        "machine_name": "g1",
        "lane": "gpu",
        "admission_role": "primary",
        "candidate": candidate_payload,
        "offer": {**offer_payload, "request_id": "2" * 32},
    }
    modern_params = {
        **base_params,
        "visible_gpus": [0, 1, 2, 3],
        "reserved_gpus": [0, 1],
        "draining_gpus": [],
        "external_busy_gpus": [],
        "capacity_known": True,
        "group_usage_known": True,
        "provisional_offer_deducted": True,
        "provisional_offer_gpus": 2,
        "provisional_offer_task_id": t_comp.task_id,
    }
    modern_req = _make_request(
        cfg,
        op_kind="scheduler_claim",
        params=modern_params,
        req_id="2" * 32,
        provisional_offer_id="d" * 16,
    )
    modern_out = scheduler_ops._scheduler_claim_op(modern_req, cfg.runtime_root, {}, _FakeFence())  # type: ignore[arg-type]
    assert modern_out["outcome"] == "no_claim"
    assert modern_out["reason"] == "held_by_gather"

    # Historical v1.4.6 controller sends cursor=None and receives v1.4.6-accepted "gather_changed".
    hist_params = {
        **base_params,
        "cursor": None,
        "offer": {**offer_payload, "request_id": "3" * 32},
    }
    hist_req = _make_request(
        cfg,
        op_kind="scheduler_claim",
        params=hist_params,
        req_id="3" * 32,
        provisional_offer_id="d" * 16,
    )
    hist_out = scheduler_ops._scheduler_claim_op(hist_req, cfg.runtime_root, {}, _FakeFence())  # type: ignore[arg-type]
    assert hist_out["outcome"] == "no_claim"
    assert hist_out["reason"] == "gather_changed"
