"""Unit tests for unified ranked candidate claim validation and deduplicated runtime helpers."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io.protocol import quiescence
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.machine_state import publish_machine_snapshots
from qqtools.plugins.qexp.queue_providers.ranked_v1.provider import RankedV1QueueProvider
from qqtools.plugins.qexp.runtime.admission_contexts import LockedMutationContext, ProjectReadContext
from qqtools.plugins.qexp.runtime.gather import (
    GatherSlotRecord,
    allocate_gather_generation,
    new_gather_id,
    write_gather_slot,
)
from qqtools.plugins.qexp.runtime.paths import shared_paths
from qqtools.plugins.qexp.runtime.queue_contracts import (
    HealthFinding,
    MachineView,
    Selected,
    SelectionContext,
    is_initial_empty_legacy_probe_state,
    working_directory_reason,
)
from qqtools.plugins.qexp.runtime.ready_v3 import ReadyIndex
from qqtools.plugins.qexp.runtime.ready_v3 import facade as ready_v3_facade
from qqtools.plugins.qexp.runtime.ready_v3.layout import ready_v3_dirty_marker_path
from qqtools.plugins.qexp.runtime.records import TaskRecord, utc_now
from qqtools.plugins.qexp.runtime.scheduling_mutations import set_gather_overlay
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.project_io_transitions import claim_project_io_candidate


def _setup_ranked_project(tmp_path: Path) -> tuple[RootConfig, str, str]:
    proj = (tmp_path / "proj").resolve()
    proj.mkdir(parents=True, exist_ok=True)
    shared = (proj / ".qexp").resolve()
    runtime = MachineRuntime((tmp_path / "rt").resolve())
    initialize_machine(runtime, "g1")
    init_shared_root(shared, "g1", runtime_root=runtime.root)
    project_id = read_json(shared / "project" / "identity.json")["project"]["project_id"]
    binding = runtime.add_binding(shared, "g1")
    proj_paths = runtime.project_paths(project_id)
    cfg = RootConfig.from_canonical_paths(shared, proj, "g1", proj_paths["root"])

    atomic_replace(
        shared_paths(shared)["clock_observations"] / "g1" / "obs_g1.json",
        {
            "clock_observation": {
                "observation_id": "obs_g1",
                "provider": "test",
                "observed_at": utc_now(),
                "clock_error_bound_seconds": 1.0,
            }
        },
    )
    publish_machine_snapshots(
        cfg,
        instance_id="inst-g1",
        pid=1234,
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
    return cfg, project_id, binding.generation


def _make_claim_offer(
    cfg: RootConfig,
    task: TaskRecord,
    *,
    project_id: str,
    reg_gen: str,
    gpu_ids: tuple[int, ...],
) -> dict[str, Any]:
    attempt_num = int(task.attempt_control["next_attempt_number"])
    attempt_id = f"{task.task_id}-attempt-{attempt_num}"
    token = int(task.claim_control["fencing_epoch"]) + 1
    lane = "cpu" if task.spec.is_cpu_only else "gpu"
    res_id = f"res_{task.task_id}_{attempt_num}"
    return {
        "offer_id": res_id,
        "acquisition_id": f"acq_{task.task_id}_{attempt_num}",
        "reservation_id": res_id,
        "executor_epoch": "e" * 32,
        "request_id": f"req_{task.task_id}_{attempt_num}",
        "project_id": project_id,
        "shared_root": str(cfg.shared_root),
        "registration_generation": reg_gen,
        "task_id": task.task_id,
        "attempt_id": attempt_id,
        "attempt_number": attempt_num,
        "fencing_token": token,
        "lane": lane,
        "gpu_ids": list(gpu_ids),
        "cpu_slots": int(task.spec.requested_cpus or 0) if lane == "cpu" else 0,
        "group_name": task.group_name,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "admitted_as_borrow": False,
    }


def _wire_candidate_from_selection(sel: Selected, task: TaskRecord) -> dict[str, Any]:
    cand = sel.candidate
    ev = sel.queue_evidence
    payload: dict[str, Any] = {
        "scheduling_model": ev.get("scheduling_model", "ranked_queue_v1"),
        "kind": ev["kind"],
        "task_id": cand.task_id,
        "task_revision": cand.task_revision,
        "ready_generation": cand.ready_generation,
        "queue_rank": ev["queue_rank"],
        "lane": cand.lane,
        "admission_role": cand.admission_role,
        "requested_gpus": cand.requested_gpus,
        "requested_cpus": cand.requested_cpus,
        "group_name": cand.group_name,
        "attempt_number": cand.attempt_number,
        "attempt_id": cand.attempt_id or f"{task.task_id}-attempt-{cand.attempt_number}",
        "fencing_token": cand.fencing_token,
    }
    if ev["kind"] == "ready_v3_bucket_entry":
        payload["bucket_key"] = ev["bucket_key"]
        payload["bucket_revision"] = ev["bucket_revision"]
    elif ev["kind"] == "active_gather_target":
        payload["gather_id"] = ev["gather_id"]
        payload["gather_generation"] = ev["gather_generation"]
    return payload


def test_claim_and_provider_reject_missing_and_mismatched_queue_rank(tmp_path: Path) -> None:
    cfg, project_id, reg_gen = _setup_ranked_project(tmp_path)
    task = submit(cfg, ["echo", "rank"], requested_gpus=1)

    provider = RankedV1QueueProvider()
    mv = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    sel_res = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="g", free_capacity=4
        ),
        mv,
    )
    assert isinstance(sel_res.outcome, Selected)
    cand = sel_res.outcome.candidate
    ev = dict(sel_res.outcome.queue_evidence)
    locked_ctx = LockedMutationContext(config=cfg)

    assert provider.validate_candidate_locked(locked_ctx, cand, ev, mv).valid is True

    # Missing queue_rank
    ev_missing = {k: v for k, v in ev.items() if k != "queue_rank"}
    val_missing = provider.validate_candidate_locked(locked_ctx, cand, ev_missing, mv)
    assert val_missing.valid is False
    assert val_missing.reason == "ready_changed"

    # Explicit None queue_rank
    val_none = provider.validate_candidate_locked(locked_ctx, cand, {**ev, "queue_rank": None}, mv)
    assert val_none.valid is False
    assert val_none.reason == "ready_changed"

    # Mismatched queue_rank
    val_mismatch = provider.validate_candidate_locked(
        locked_ctx, cand, {**ev, "queue_rank": int(ev["queue_rank"]) + 99}, mv
    )
    assert val_mismatch.valid is False
    assert val_mismatch.reason == "ready_changed"

    # Production claim_project_io_candidate parity for missing, None, and mismatched queue_rank
    wire_cand = _wire_candidate_from_selection(sel_res.outcome, task)
    offer = _make_claim_offer(cfg, task, project_id=project_id, reg_gen=reg_gen, gpu_ids=(0,))

    for bad_cand in (
        {k: v for k, v in wire_cand.items() if k != "queue_rank"},
        {**wire_cand, "queue_rank": None},
        {**wire_cand, "queue_rank": int(wire_cand["queue_rank"]) + 99},
    ):
        res = claim_project_io_candidate(
            cfg,
            bad_cand,
            offer,
            project_id=project_id,
            registration_generation=reg_gen,
            admission_role="primary",
            source_revisions={},
            mutation_fence=lambda: None,
        )
        assert res == {"outcome": "no_claim", "reason": "ready_changed"}


def test_claim_and_provider_parity_across_rejection_reasons(tmp_path: Path) -> None:
    cfg, project_id, reg_gen = _setup_ranked_project(tmp_path)
    task = submit(cfg, ["echo", "rejections"], requested_gpus=1)

    provider = RankedV1QueueProvider()
    mv = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    sel_res = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="g", free_capacity=4
        ),
        mv,
    )
    assert isinstance(sel_res.outcome, Selected)
    cand = sel_res.outcome.candidate
    ev = dict(sel_res.outcome.queue_evidence)
    wire_cand = _wire_candidate_from_selection(sel_res.outcome, task)
    offer = _make_claim_offer(cfg, task, project_id=project_id, reg_gen=reg_gen, gpu_ids=(0,))
    locked_ctx = LockedMutationContext(config=cfg)

    def _assert_both_reject(
        *,
        ev_override: dict[str, Any] | None = None,
        cand_override: dict[str, Any] | None = None,
        expected_reason: str,
    ) -> None:
        prov_res = provider.validate_candidate_locked(locked_ctx, cand, ev_override or ev, mv)
        assert prov_res.valid is False
        assert prov_res.reason == expected_reason
        claim_res = claim_project_io_candidate(
            cfg,
            cand_override or wire_cand,
            offer,
            project_id=project_id,
            registration_generation=reg_gen,
            admission_role="primary",
            source_revisions={},
            mutation_fence=lambda: None,
        )
        assert claim_res == {"outcome": "no_claim", "reason": expected_reason}

    # 1. Wrong bucket_key -> ready_changed
    _assert_both_reject(
        ev_override={**ev, "bucket_key": "machine.g1/wrong"},
        cand_override={**wire_cand, "bucket_key": "machine.g1/wrong"},
        expected_reason="ready_changed",
    )

    # 2. Invalid kind -> candidate_invalid
    _assert_both_reject(
        ev_override={**ev, "kind": "unknown_kind"},
        cand_override={**wire_cand, "kind": "unknown_kind"},
        expected_reason="candidate_invalid",
    )

    # 3. Scheduling model mismatch -> scheduling_model_mismatch
    _assert_both_reject(
        ev_override={**ev, "scheduling_model": "cursor_v1"},
        cand_override={**wire_cand, "scheduling_model": "cursor_v1"},
        expected_reason="scheduling_model_mismatch",
    )

    # 4. Dirty ready_v3 marker -> ready_changed
    dirty_path = ready_v3_dirty_marker_path(cfg.shared_root, "op_test_dirty")
    atomic_replace(dirty_path, {"operation_id": "op_test_dirty", "state": "staged"})
    try:
        _assert_both_reject(expected_reason="ready_changed")
    finally:
        dirty_path.unlink(missing_ok=True)

    # 5. Paused task -> candidate_stale
    loaded = load_task(cfg, task.task_id)
    paused = load_task(cfg, task.task_id)
    assert paused.scheduling is not None
    paused.scheduling["paused"] = True
    paused.scheduling["paused_at"] = utc_now()
    save_task(cfg, paused)
    try:
        _assert_both_reject(expected_reason="candidate_stale")
    finally:
        save_task(cfg, loaded)

    # 6. Active gather target mismatch -> gather_changed
    prev_task = load_task(cfg, task.task_id)
    gather_task = load_task(cfg, task.task_id)
    slot = GatherSlotRecord(
        schema_version=1,
        state="active",
        project_id=project_id,
        machine_name="g1",
        registration_generation=reg_gen,
        task_id=gather_task.task_id,
        group_name=gather_task.group_name,
        requested_gpus=gather_task.spec.requested_gpus,
        gather_id=new_gather_id(),
        generation=allocate_gather_generation(cfg.shared_root, "g1"),
        created_at=utc_now(),
        created_by_machine="g1",
    )
    write_gather_slot(cfg.shared_root, slot)
    set_gather_overlay(gather_task, slot.to_overlay(), bump_ready_generation=True)
    save_task(cfg, gather_task)
    ReadyIndex(cfg).publish_locked(previous_task=prev_task, current_task=gather_task)
    gather_task = load_task(cfg, task.task_id)
    sel_gather = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="g", free_capacity=4
        ),
        mv,
    )
    assert isinstance(sel_gather.outcome, Selected)
    assert sel_gather.outcome.queue_evidence["kind"] == "active_gather_target"
    g_cand = sel_gather.outcome.candidate
    g_ev = dict(sel_gather.outcome.queue_evidence)
    g_wire = _wire_candidate_from_selection(sel_gather.outcome, gather_task)
    g_offer = _make_claim_offer(cfg, gather_task, project_id=project_id, reg_gen=reg_gen, gpu_ids=(0,))

    assert (
        provider.validate_candidate_locked(locked_ctx, g_cand, {**g_ev, "gather_id": "gth_wrong"}, mv).reason
        == "gather_changed"
    )
    assert claim_project_io_candidate(
        cfg,
        {**g_wire, "gather_id": "gth_wrong"},
        g_offer,
        project_id=project_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    ) == {"outcome": "no_claim", "reason": "gather_changed"}


def test_deduplicated_helpers_working_directory_probe_state_and_health_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert HealthFinding is ready_v3_facade.HealthFinding
    finding = HealthFinding(code="ok", severity="warning", message="msg", details={"k": 1})
    assert finding.to_dict() == {"code": "ok", "severity": "warning", "message": "msg", "details": {"k": 1}}

    # working_directory_reason
    missing_dir = tmp_path / "does_not_exist"
    assert working_directory_reason(SimpleNamespace(working_directory=str(missing_dir))) == "missing"

    file_path = tmp_path / "a_file"
    file_path.write_text("x", encoding="utf-8")
    assert working_directory_reason(SimpleNamespace(working_directory=str(file_path))) == "not_directory"

    valid_dir = tmp_path / "valid_dir"
    valid_dir.mkdir()
    assert working_directory_reason(SimpleNamespace(working_directory=str(valid_dir))) is None

    monkeypatch.setattr(os, "access", lambda _path, _mode: False)
    assert working_directory_reason(SimpleNamespace(working_directory=str(valid_dir))) == "not_readable_or_searchable"
    monkeypatch.undo()

    def _raise_oserror(self: Path) -> bool:
        raise OSError("stat failed")

    monkeypatch.setattr(Path, "exists", _raise_oserror)
    assert working_directory_reason(SimpleNamespace(working_directory=str(valid_dir))) == "unreadable"
    monkeypatch.undo()

    # is_initial_empty_legacy_probe_state (re-exported by quiescence)
    assert quiescence.is_initial_empty_legacy_probe_state is is_initial_empty_legacy_probe_state
    valid_probe = {
        "routes": {
            "shared": {"is_complete": False, "revision": 0, "cursor": None, "recheck": None},
            "home": {"is_complete": False, "revision": None, "cursor": None, "recheck": None},
        },
        "next_recheck_scope": None,
        "pending_scopes": ["shared", "home"],
    }
    assert is_initial_empty_legacy_probe_state(valid_probe) is True
    assert is_initial_empty_legacy_probe_state({**valid_probe, "scheduling_model": "ranked_queue_v1"}) is False
    assert is_initial_empty_legacy_probe_state({**valid_probe, "pending_scopes": ["shared", "shared"]}) is False
    assert is_initial_empty_legacy_probe_state({**valid_probe, "pending_scopes": ["other"]}) is False
    assert is_initial_empty_legacy_probe_state({**valid_probe, "pending_scopes": ["shared", "home", "shared"]}) is False


def test_claim_rejects_none_and_non_int_ready_generation(tmp_path: Path) -> None:
    cfg, project_id, reg_gen = _setup_ranked_project(tmp_path)
    task = submit(cfg, ["echo", "ready-gen"], requested_gpus=1)

    provider = RankedV1QueueProvider()
    mv = MachineView(machine_name="g1", visible_gpus=(0, 1, 2, 3), unreserved_gpu_capacity=4)
    sel_res = provider.select_next(
        ProjectReadContext(config=cfg),
        SelectionContext(
            machine_name="g1", lane="gpu", admission_role="primary", binding_generation="g", free_capacity=4
        ),
        mv,
    )
    assert isinstance(sel_res.outcome, Selected)
    wire_cand = _wire_candidate_from_selection(sel_res.outcome, task)
    offer = _make_claim_offer(cfg, task, project_id=project_id, reg_gen=reg_gen, gpu_ids=(0,))

    for bad_ready_generation in (None, True, False, "0"):
        res = claim_project_io_candidate(
            cfg,
            {**wire_cand, "ready_generation": bad_ready_generation},
            offer,
            project_id=project_id,
            registration_generation=reg_gen,
            admission_role="primary",
            source_revisions={},
            mutation_fence=lambda: None,
        )
        assert res == {"outcome": "no_claim", "reason": "ready_changed"}

    missing_res = claim_project_io_candidate(
        cfg,
        {k: v for k, v in wire_cand.items() if k != "ready_generation"},
        offer,
        project_id=project_id,
        registration_generation=reg_gen,
        admission_role="primary",
        source_revisions={},
        mutation_fence=lambda: None,
    )
    assert missing_res == {"outcome": "no_claim", "reason": "ready_changed"}
