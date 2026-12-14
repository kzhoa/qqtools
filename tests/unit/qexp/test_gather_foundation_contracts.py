"""Unit tests for Wave 1 Gather foundation contracts and DEV-05/08/09/12/13/20 fixes."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root
from qqtools.plugins.qexp.agent.project_io.protocol.queue_adapter import (
    selection_result_to_project_io_result,
    selection_result_to_wire,
    wire_to_selection_result,
)
from qqtools.plugins.qexp.agent.project_io.protocol.records import (
    PROJECT_IO_PROTOCOL_VERSION,
    ProjectIORequest,
    ProjectIOResult,
)
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_dispatch_plan import PrimaryCandidateObservation, evaluate_primary_candidate
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import (
    RankedV1QueueProvider,
    _selection_result_from_raw,
    _witness_digest,
)
from qqtools.plugins.qexp.runtime.gather import (
    GATHER_WRITER_CAPABILITY,
    GatherSlotRecord,
    validate_gather_target_capability,
)
from qqtools.plugins.qexp.runtime.gather_policy import (
    evaluate_gather_competitor_admission,
    evaluate_gather_policy,
    gather_primary_demand_state,
    gather_quiescence_state,
)
from qqtools.plugins.qexp.runtime.locks import gather_slot_locks
from qqtools.plugins.qexp.runtime.paths import (
    gather_generation_path,
    gather_slot_path,
    lock_path,
    machine_registration_path,
    shared_paths,
)
from qqtools.plugins.qexp.runtime.project_format import RANKED_QUEUE_CAPABILITY
from qqtools.plugins.qexp.runtime.queue_contracts import (
    BudgetExhausted,
    MachineView,
    ProjectReadContext,
    Selected,
    SelectionContext,
    SliceBudget,
)
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec
from qqtools.plugins.qexp.runtime.scheduling_mutations import GatherOverlay, pause_task_scheduling, set_gather_overlay
from qqtools.plugins.qexp.runtime.store import atomic_replace
from qqtools.plugins.qexp.runtime.upgrade.ranked_queue_activation import activate_ranked_queue


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze_json(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(v) for v in value)
    return value


def _make_cfg(tmp_path: Path, machine_name: str = "g1") -> RootConfig:
    cfg = init_shared_root(
        (tmp_path / "proj" / ".qexp").resolve(),
        machine_name,
        runtime_root=(tmp_path / "machine" / machine_name).resolve(),
    )
    activate_ranked_queue(cfg)
    return cfg


def _write_target_registration_and_agent(
    cfg: RootConfig,
    *,
    machine_name: str = "g1",
    reg_state: str = "eligible",
    reg_generation: str = "reg-gen-1",
    agent_reg_generation: str | None = None,
    expires_delta: timedelta = timedelta(hours=1),
    heartbeat_delta: timedelta = timedelta(seconds=0),
    heartbeat_interval: float = 10.0,
    observed_state: str = "idle",
    writer_capabilities: list[str] | None = None,
    gpu_policy: dict[str, Any] | None = None,
) -> datetime:
    now = datetime(2026, 12, 14, 6, 0, 0, tzinfo=timezone.utc)
    from qqtools.plugins.qexp.runtime.project_activation import read_project_id

    project_id = read_project_id(cfg.shared_root)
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
    if reg_state == "retired":
        reg_payload["registration"].update(
            {
                "retired_generation": reg_generation,
                "retired_at": now.isoformat().replace("+00:00", "Z"),
                "retired_by_machine": "g2",
                "retired_reason": "test_retire",
            }
        )
    atomic_replace(machine_registration_path(cfg.shared_root, machine_name), reg_payload)

    caps = [RANKED_QUEUE_CAPABILITY, GATHER_WRITER_CAPABILITY] if writer_capabilities is None else writer_capabilities
    policy = {"visible_status": "available", "visible_gpu_ids": [0, 1, 2, 3]} if gpu_policy is None else gpu_policy
    agent_path = shared_paths(cfg.shared_root)["machines"] / machine_name / "state" / "agent.json"
    atomic_replace(
        agent_path,
        {
            "agent": {
                "machine_name": machine_name,
                "instance_id": f"inst-{machine_name}",
                "pid": 12345,
                "configured_mode": "active",
                "observed_state": observed_state,
                "started_at": (now - timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
                "heartbeat_at": (now + heartbeat_delta).isoformat().replace("+00:00", "Z"),
                "heartbeat_interval_seconds": heartbeat_interval,
                "registration_generation": agent_reg_generation or reg_generation,
                "writer_capabilities": caps,
                "gpu_policy": policy,
            }
        },
    )
    return now


# ---------------------------------------------------------------------------
# 1. Paths, locks, slot validation, and pause_task_scheduling
# ---------------------------------------------------------------------------


def test_gather_paths_locks_and_slot_strict_validation(tmp_path: Path) -> None:
    root = tmp_path / ".qexp"
    assert gather_slot_path(root, "g1") == root / "scheduling" / "gathers" / "g1.json"
    assert gather_generation_path(root, "g1") == root / "scheduling" / "gathers" / "generations" / "g1.json"
    assert lock_path(root, "gathers", "g1") == root / "locks" / "gathers" / "g1.lock"

    with gather_slot_locks(root, ["g2", "g1", "g2"]) as acquired:
        assert acquired is True

    valid_doc = {
        "gather": {
            "schema_version": 1,
            "state": "active",
            "project_id": "proj-1",
            "machine_name": "g1",
            "registration_generation": "reg-1",
            "task_id": "task_1",
            "group_name": None,
            "requested_gpus": 4,
            "gather_id": "gth_0123456789abcdef",
            "generation": 1,
            "created_at": "2026-12-14T06:00:00Z",
            "created_by_machine": "g2",
        }
    }
    rec = GatherSlotRecord.from_dict(valid_doc)
    assert rec.to_overlay() == GatherOverlay(gather_id="gth_0123456789abcdef", target_machine="g1", generation=1)
    assert rec.matches_overlay({"gather_id": "gth_0123456789abcdef", "target_machine": "g1", "generation": 1})

    # Reject bool-as-int, extra keys, bad state, bad gather_id
    with pytest.raises(ValueError):
        GatherSlotRecord.from_dict({"gather": {**valid_doc["gather"], "requested_gpus": True}})
    with pytest.raises(ValueError):
        GatherSlotRecord.from_dict({"gather": {**valid_doc["gather"], "generation": True}})
    with pytest.raises(ValueError):
        GatherSlotRecord.from_dict({"gather": {**valid_doc["gather"], "extra": 1}})
    with pytest.raises(ValueError):
        GatherSlotRecord.from_dict({"gather": {**valid_doc["gather"], "state": "stale"}})
    with pytest.raises(ValueError):
        GatherSlotRecord.from_dict({"gather": {**valid_doc["gather"], "gather_id": "bad_id"}})


def test_pause_task_scheduling_clears_gather_in_single_bump() -> None:
    task = TaskRecord.new_ranked(
        task_id="task_p",
        machine="g1",
        spec=TaskSpec(command=["python", "train.py"], working_directory="/tmp", requested_gpus=4),
        queue_rank=1,
        group_name=None,
        placement_mode="machines",
        placement_machines=["g1"],
    )
    task.ready_generation = 1
    set_gather_overlay(task, GatherOverlay(gather_id="gth_abcd", target_machine="g1", generation=1))
    assert task.ready_generation == 2
    gen = pause_task_scheduling(task, paused_at="2026-12-14T06:00:00Z")
    assert gen == 3
    assert task.scheduling["paused"] is True
    assert task.scheduling["gather"] is None


# ---------------------------------------------------------------------------
# 2. Pure gather_policy decision table & provisional offer accounting
# ---------------------------------------------------------------------------


def test_gather_policy_decision_table_and_competitors() -> None:
    # 1. Permanently infeasible (C < W due to draining GPUs)
    mv_drain = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), draining_gpus=(3,), unreserved_gpu_capacity=3)
    d_infeasible = evaluate_gather_policy(mv_drain, requested_gpus=4, target_task_id="t_wide")
    assert d_infeasible.state == "permanently_infeasible"
    assert d_infeasible.maintenance_hint == "gather_released_infeasible"
    assert gather_primary_demand_state(d_infeasible) == "no_primary_demand"
    assert gather_quiescence_state(d_infeasible) == "quiescent"

    # 2. Permanently infeasible (W > L)
    mv_ok = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    d_limit = evaluate_gather_policy(mv_ok, requested_gpus=4, group_gpu_limit=2, target_task_id="t_wide")
    assert d_limit.state == "permanently_infeasible"

    # 3. Unresolved evidence (unknown capacity / group usage / stale) cannot fabricate infeasibility
    mv_unknown = MachineView(machine_name="g1", visible_gpus=(), capacity_known=False)
    d_unknown = evaluate_gather_policy(mv_unknown, requested_gpus=4, target_task_id="t_wide")
    assert d_unknown.state == "unresolved"
    assert gather_primary_demand_state(d_unknown) == "unresolved"
    assert gather_quiescence_state(d_unknown) == "pending"
    assert evaluate_gather_competitor_admission(d_unknown, competitor_gpus=1, same_group=False).allowed is False
    assert evaluate_gather_competitor_admission(d_unknown, competitor_gpus=0, same_group=False).allowed is True

    # 4. External VRAM suspended under skip-busy (C >= W, C_ext < W)
    mv_ext = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        external_busy_gpus=(0,),
        external_vram_policy="skip-busy",
        unreserved_gpu_capacity=3,
    )
    d_ext = evaluate_gather_policy(mv_ext, requested_gpus=4, target_task_id="t_wide")
    assert d_ext.state == "external_vram_suspended"
    assert d_ext.barrier_active is False
    assert gather_primary_demand_state(d_ext) == "no_primary_demand"
    assert evaluate_gather_competitor_admission(d_ext, competitor_gpus=2, same_group=True).allowed is True
    assert evaluate_gather_competitor_admission(d_ext, competitor_gpus=4, same_group=True).allowed is False

    # Under ignore policy, external_busy_gpus are not excluded
    mv_ignore = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        external_busy_gpus=(0,),
        external_vram_policy="ignore",
        unreserved_gpu_capacity=4,
    )
    assert evaluate_gather_policy(mv_ignore, requested_gpus=4, target_task_id="t_wide").state == "runnable"

    # 5. Local Worker quota draining (W <= L, A + W > L)
    mv_6 = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3, 4, 5), unreserved_gpu_capacity=6)
    d_quota = evaluate_gather_policy(
        mv_6, requested_gpus=4, group_gpu_usage=2, group_gpu_limit=4, target_task_id="t_wide"
    )
    assert d_quota.state == "local_quota_draining"
    assert gather_primary_demand_state(d_quota) == "waiting_for_aggregation"
    assert gather_quiescence_state(d_quota) == "active"
    assert evaluate_gather_competitor_admission(d_quota, competitor_gpus=1, same_group=True).allowed is False
    assert evaluate_gather_competitor_admission(d_quota, competitor_gpus=2, same_group=False).allowed is True
    assert evaluate_gather_competitor_admission(d_quota, competitor_gpus=3, same_group=False).allowed is False
    assert evaluate_gather_competitor_admission(d_quota, competitor_gpus=0, same_group=True).allowed is True

    # 6. Accumulating (U < W)
    mv_acc = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(0, 1),
        unreserved_gpu_capacity=2,
    )
    d_acc = evaluate_gather_policy(mv_acc, requested_gpus=4, target_task_id="t_wide")
    assert d_acc.state == "accumulating"
    assert gather_primary_demand_state(d_acc) == "waiting_for_aggregation"
    assert gather_quiescence_state(d_acc) == "active"
    assert evaluate_gather_competitor_admission(d_acc, competitor_gpus=1, same_group=False).allowed is False
    assert evaluate_gather_competitor_admission(d_acc, competitor_gpus=0, same_group=False).allowed is True

    # 7. Runnable (U >= W, A + W <= L) with surplus competitor checks
    mv_8 = MachineView(machine_name="g1", visible_gpus=tuple(range(8)), unreserved_gpu_capacity=6, reserved_gpus=(0, 1))
    d_run = evaluate_gather_policy(
        mv_8, requested_gpus=4, group_gpu_usage=2, group_gpu_limit=6, target_task_id="t_wide"
    )
    assert d_run.state == "runnable"
    assert d_run.target_runnable is True
    assert gather_primary_demand_state(d_run) == "runnable_now"
    # Same-group competitor: U - 2 = 4 >= 4, A + 2 + 4 = 8 > 6 -> blocked
    assert evaluate_gather_competitor_admission(d_run, competitor_gpus=2, same_group=True).allowed is False
    # Other-group competitor: U - 2 = 4 >= 4 -> allowed; U - 3 = 3 < 4 -> blocked
    assert evaluate_gather_competitor_admission(d_run, competitor_gpus=2, same_group=False).allowed is True
    assert evaluate_gather_competitor_admission(d_run, competitor_gpus=3, same_group=False).allowed is False


def test_gather_policy_provisional_offer_accounting() -> None:
    # Case 1: 8 visible, target width 4, competitor offer 4 (already deducted -> U=4)
    mv_comp_deducted = MachineView(
        machine_name="g1",
        visible_gpus=tuple(range(8)),
        reserved_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=4,
        provisional_offer_deducted=True,
        provisional_offer_gpus=4,
        provisional_offer_task_id="t_comp",
    )
    d1 = evaluate_gather_policy(mv_comp_deducted, requested_gpus=4, target_task_id="t_wide")
    assert d1.state == "runnable"
    assert (
        evaluate_gather_competitor_admission(
            d1,
            competitor_gpus=4,
            same_group=False,
            machine_view=mv_comp_deducted,
            competitor_task_id="t_comp",
        ).allowed
        is True
    )

    # Case 2: 8 visible, target width 4, competitor offer 2, another Project holds 4 -> U=4, 4-2=2 < 4 -> blocked
    mv_other_proj = MachineView(
        machine_name="g1",
        visible_gpus=tuple(range(8)),
        reserved_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=4,
        provisional_offer_deducted=False,
        provisional_offer_gpus=2,
        provisional_offer_task_id="t_comp",
    )
    d2 = evaluate_gather_policy(mv_other_proj, requested_gpus=4, target_task_id="t_wide")
    assert (
        evaluate_gather_competitor_admission(
            d2,
            competitor_gpus=2,
            same_group=False,
            machine_view=mv_other_proj,
            competitor_task_id="t_comp",
        ).allowed
        is False
    )

    # Case 3: 4 visible, target width 4, target offer already deducted -> target still runnable
    mv_target_deducted = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(0, 1, 2, 3),
        unreserved_gpu_capacity=0,
        provisional_offer_deducted=True,
        provisional_offer_gpus=4,
        provisional_offer_task_id="t_wide",
    )
    d3 = evaluate_gather_policy(mv_target_deducted, requested_gpus=4, target_task_id="t_wide")
    assert d3.state == "runnable"
    assert d3.u_usable == 4

    # Case 4: 4 visible, target width 4, stale target offer (width 2 != 4) -> not credited
    mv_stale_offer = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(0, 1),
        unreserved_gpu_capacity=2,
        provisional_offer_deducted=True,
        provisional_offer_gpus=2,
        provisional_offer_task_id="t_wide",
    )
    d4 = evaluate_gather_policy(mv_stale_offer, requested_gpus=4, target_task_id="t_wide")
    assert d4.state == "accumulating"

    # Case 5: external_vram_suspended with competitor offer already deducted and u_usable=0
    mv_ext_suspended = MachineView(
        machine_name="g1",
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(0, 1),
        unreserved_gpu_capacity=0,
        external_busy_gpus=(2, 3),
        external_vram_policy="skip-busy",
        provisional_offer_deducted=True,
        provisional_offer_gpus=2,
        provisional_offer_task_id="t_comp",
    )
    d5 = evaluate_gather_policy(mv_ext_suspended, requested_gpus=4, target_task_id="t_wide")
    assert d5.state == "external_vram_suspended"
    assert d5.u_usable == 0
    assert (
        evaluate_gather_competitor_admission(
            d5,
            competitor_gpus=2,
            same_group=False,
            machine_view=mv_ext_suspended,
            competitor_task_id="t_comp",
        ).allowed
        is True
    )
    other_comp = evaluate_gather_competitor_admission(
        d5,
        competitor_gpus=2,
        same_group=False,
        machine_view=mv_ext_suspended,
        competitor_task_id="t_other",
    )
    assert other_comp.allowed is False
    assert other_comp.reason == "waiting_gpus"


# ---------------------------------------------------------------------------
# 3. validate_gather_target_capability
# ---------------------------------------------------------------------------


def test_validate_gather_target_capability_matrix(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    now = _write_target_registration_and_agent(cfg)
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).eligible is True

    _write_target_registration_and_agent(cfg, writer_capabilities=[RANKED_QUEUE_CAPABILITY])
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).reason == "missing_gather_capability"

    _write_target_registration_and_agent(cfg, heartbeat_delta=timedelta(seconds=-31))
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).reason == "heartbeat_stale"

    _write_target_registration_and_agent(cfg, heartbeat_delta=timedelta(seconds=10))
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).reason == "heartbeat_future_skew"

    _write_target_registration_and_agent(cfg, expires_delta=timedelta(seconds=-1))
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).reason == "registration_lease_expired"

    _write_target_registration_and_agent(cfg, reg_state="retired")
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).reason == "registration_retired"

    _write_target_registration_and_agent(cfg, agent_reg_generation="reg-gen-old")
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).reason == "registration_generation_mismatch"

    _write_target_registration_and_agent(cfg, gpu_policy={"visible_status": "unavailable"})
    assert validate_gather_target_capability(cfg, "g1", now_utc=now).reason == "invalid_gpu_policy"


# ---------------------------------------------------------------------------
# 4. DEV-05, DEV-08, DEV-09, DEV-12, DEV-13, DEV-20 regressions
# ---------------------------------------------------------------------------


def _base_io_meta(shared_root: str = "/tmp/proj/.qexp") -> dict[str, Any]:
    return {
        "protocol_version": PROJECT_IO_PROTOCOL_VERSION,
        "runtime_id": "a" * 64,
        "executor_epoch": "b" * 32,
        "request_id": "c" * 32,
        "project_id": "0123456789abcdef",
        "canonical_shared_root": shared_root,
        "registration_generation": "reg_1",
        "registry_revision": 1,
        "source_revisions": {},
        "provisional_offer_id": None,
        "prepared_at": "2026-12-14T06:00:00Z",
    }


def test_dev05_no_primary_demand_requires_emptiness_witness() -> None:
    req = ProjectIORequest(
        **_base_io_meta(),
        operation_kind="scheduler_primary_probe",
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "round_id": "d" * 32,
            "phase": "scan",
            "capacity_digest": "e" * 64,
            "visible_capacity": 4,
            "free_capacity": 2,
            "group_gpu_usage": {},
            "probe_state": None,
        },
    )
    bad_evidence = {
        "scheduling_model": "ranked_queue_v1",
        "demand": "no_primary_demand",
        "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
        "route_revisions": None,
    }
    with pytest.raises(ValueError, match="emptiness_witness"):
        ProjectIOResult(
            request=req,
            status="completed",
            reason_code=None,
            completed_at="2026-12-14T06:00:01Z",
            evidence=bad_evidence,
        )
    good_evidence = {
        "scheduling_model": "ranked_queue_v1",
        "demand": "no_primary_demand",
        "probe_state": {"scheduling_model": "ranked_queue_v1", "continuation": None},
        "route_revisions": None,
        "emptiness_witness": {
            "scheduling_model": "ranked_queue_v1",
            "index_revision": 0,
            "rebuild_generation": 0,
            "owners_revision": 0,
            "owners_digest": "0" * 16,
            "groups_digest": "0" * 16,
            "activation_epoch": None,
            "activation_sequence": None,
            "min_aggregation_needed": None,
            "min_exceeded_visible_needed": None,
            "limit_blocked_group_usage": {},
            "earliest_offer_deadline_utc": None,
        },
    }
    good_res = ProjectIOResult(
        request=req,
        status="completed",
        reason_code=None,
        completed_at="2026-12-14T06:00:01Z",
        evidence=good_evidence,
    )
    raw_wire = json.loads(json.dumps(good_res.to_dict()))
    del raw_wire["project_io_result"]["evidence"]["emptiness_witness"]
    with pytest.raises(ValueError, match="emptiness_witness"):
        ProjectIOResult.from_dict(raw_wire)


def test_dev08_budget_exhausted_none_continuation_round_trips(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    raw = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "none",
        "reason": "slice_exhausted",
        "candidate": None,
        "continuation": None,
        "witness": {"index_revision": 0},
        "compaction_needed": False,
    }
    sel = _selection_result_from_raw(raw)
    assert isinstance(sel.outcome, BudgetExhausted)
    assert sel.outcome.next_continuation != {}

    req = ProjectIORequest(
        **_base_io_meta(str(cfg.shared_root)),
        operation_kind="scheduler_observe",
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": "ns-1",
            "free_capacity": 4,
            "group_gpu_usage": {},
            "ranked_continuation": None,
        },
    )
    res = selection_result_to_project_io_result(req, sel, completed_at="2026-12-14T06:00:01Z")
    reloaded = ProjectIOResult.from_dict(_freeze_json(json.loads(json.dumps(res.to_dict()))))
    decoded = wire_to_selection_result(reloaded)
    assert isinstance(decoded.outcome, BudgetExhausted)

    provider = RankedV1QueueProvider()
    next_res = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name="g1",
            lane="gpu",
            admission_role="primary",
            binding_generation="gen-1",
            free_capacity=4,
            slice_budget=SliceBudget(),
        ),
        MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4),
        continuation=decoded.outcome.next_continuation,
    )
    assert next_res.outcome is not None


def test_dev09_frozen_nested_witness_digest_stable(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import probe_ranked_primary_demand_raw

    cfg = _make_cfg(tmp_path)
    probe = probe_ranked_primary_demand_raw(cfg, machine_name="g1", lane="gpu", visible_capacity=4, free_capacity=2)
    raw_witness = dict(probe["emptiness_witness"])
    raw_witness["limit_blocked_group_usage"] = {"grp_a": 2}
    digest_plain = _witness_digest(raw_witness)
    frozen_witness = _freeze_json(json.loads(json.dumps(raw_witness)))
    assert isinstance(frozen_witness["limit_blocked_group_usage"], MappingProxyType)
    assert _witness_digest(frozen_witness) == digest_plain

    provider = RankedV1QueueProvider()
    verification = provider.verify_witness(ProjectReadContext(config=cfg), frozen_witness)
    assert verification.valid is True
    assert verification.witness_digest == digest_plain


def test_dev12_and_dev13_active_gather_target_wire_roundtrip_and_group_validation() -> None:
    raw_gather_cand = {
        "scheduling_model": "ranked_queue_v1",
        "outcome": "candidate",
        "reason": "candidate_ready",
        "candidate": {
            "scheduling_model": "ranked_queue_v1",
            "kind": "active_gather_target",
            "gather_id": "gth_0123456789abcdef",
            "gather_generation": 3,
            "task_id": "task_gather_1",
            "task_revision": 2,
            "ready_generation": 4,
            "queue_rank": 10,
            "group_name": "grp_a",
            "group_revision": 5,
            "group_dispatch_epoch": 1,
            "group_worker_set_epoch": 1,
            "worker_state_epoch": 1,
            "worker_scheduling_role": "primary",
            "gpu_limit_gpus": 4,
            "admission_role": "primary",
            "lane": "gpu",
            "requested_gpus": 4,
            "requested_cpus": 0,
            "attempt_number": 1,
            "attempt_id": "task_gather_1-attempt-1",
            "fencing_token": 7,
        },
        "continuation": None,
        "witness": {"index_revision": 1},
        "compaction_needed": False,
    }
    sel = _selection_result_from_raw(raw_gather_cand)
    assert isinstance(sel.outcome, Selected)
    assert sel.outcome.queue_evidence["kind"] == "active_gather_target"
    assert sel.outcome.queue_evidence["gather_id"] == "gth_0123456789abcdef"
    assert sel.outcome.queue_evidence["gather_generation"] == 3

    wire_ev = selection_result_to_wire(sel)
    obs_req = ProjectIORequest(
        **_base_io_meta(),
        operation_kind="scheduler_observe",
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor_namespace": "ns-1",
            "free_capacity": 4,
            "group_gpu_usage": {},
            "ranked_continuation": None,
        },
    )
    io_res = ProjectIOResult(
        request=obs_req,
        status="completed",
        reason_code=None,
        completed_at="2026-12-14T06:00:01Z",
        evidence=wire_ev,
    )
    frozen_res = ProjectIOResult.from_dict(_freeze_json(json.loads(json.dumps(io_res.to_dict()))))
    decoded = wire_to_selection_result(frozen_res)
    assert isinstance(decoded.outcome, Selected)

    claim_req = ProjectIORequest(
        **{**_base_io_meta(), "provisional_offer_id": "0" * 16},
        operation_kind="scheduler_claim",
        parameters={
            "machine_name": "g1",
            "lane": "gpu",
            "admission_role": "primary",
            "cursor": None,
            "candidate": frozen_res.evidence["candidate"],
            "offer": {
                "offer_id": "0" * 16,
                "acquisition_id": "1" * 16,
                "reservation_id": "0" * 16,
                "executor_epoch": "b" * 32,
                "request_id": "c" * 32,
                "project_id": "0123456789abcdef",
                "shared_root": "/tmp/proj/.qexp",
                "registration_generation": "reg_1",
                "task_id": "task_gather_1",
                "attempt_id": "task_gather_1-attempt-1",
                "attempt_number": 1,
                "fencing_token": 7,
                "lane": "gpu",
                "gpu_ids": [0, 1, 2, 3],
                "cpu_slots": 0,
                "group_name": "grp_a",
                "group_dispatch_epoch": 1,
                "group_worker_set_epoch": 1,
                "worker_state_epoch": 1,
                "worker_scheduling_role": "primary",
                "gpu_limit_gpus": 4,
                "admitted_as_borrow": False,
            },
        },
    )
    assert claim_req.parameters["candidate"]["kind"] == "active_gather_target"

    # DEV-12: partial group epoch fields, bool-as-int, and standalone with group fields must be rejected
    bad_partial = dict(raw_gather_cand["candidate"])
    del bad_partial["worker_state_epoch"]
    with pytest.raises(ValueError, match="complete group and worker epoch"):
        ProjectIOResult(
            request=obs_req,
            status="completed",
            reason_code=None,
            completed_at="2026-12-14T06:00:01Z",
            evidence={**wire_ev, "candidate": bad_partial},
        )

    bad_standalone = dict(raw_gather_cand["candidate"])
    bad_standalone["group_name"] = None
    with pytest.raises(ValueError, match="ungrouped candidate"):
        ProjectIOResult(
            request=obs_req,
            status="completed",
            reason_code=None,
            completed_at="2026-12-14T06:00:01Z",
            evidence={**wire_ev, "candidate": bad_standalone},
        )


def test_dev20_primary_candidate_observation_defaults_to_ranked_queue_v1() -> None:
    obs = PrimaryCandidateObservation(
        is_eligible=True,
        has_primary_group_worker=True,
        working_directory_reason=None,
        requested_gpus=4,
        visible_gpu_count=8,
        free_gpu_count=2,
    )
    assert obs.scheduling_model == "ranked_queue_v1"
    dec = evaluate_primary_candidate(obs)
    assert dec.outcome == "skip"
    assert dec.reason == "needs_aggregation"
