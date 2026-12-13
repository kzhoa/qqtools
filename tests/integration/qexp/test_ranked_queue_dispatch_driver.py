"""Card B end-to-end integration tests for Round-3 ranked-queue dispatch & Project-I/O fixes.

Covers real boundaries for:
- P1-1: True mixed-Project (cursor_v1 + ranked_queue_v1) SchedulerDispatchDriver / ProjectIOController
  where dirty ranked observations (ready_v3_dirty / ready_index_inactive) leave the sibling legacy
  cursor_v1 Project completely unaffected during cursor commits and dispatch cycles.
- P0-5: Driver validation sets (advance_scheduler_claims & validate_empty_observation) accepting
  "ready_index_inactive" ranked observation reason cleanly without raising ValueError.
- P0-8: Missing, corrupt, or unreadable referenced Group failing closed ("unresolved" / "pending")
  in probe_ranked_primary_demand, probe_ranked_quiescence, verify_ranked_primary_emptiness, and
  observe_ranked_candidate (never certifying false absence or quiescence).
- P1-8: SliceBudget bounding Group witness construction, primary emptiness verification, and
  cached dependency cleanup checks without uncharged filesystem reads.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent import dispatch_loop
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.dispatch_loop import dispatch_machine_cycle_locked
from qqtools.plugins.qexp.agent.project_io.controller import ProjectIOController
from qqtools.plugins.qexp.agent.project_io.drivers.scheduler_dispatch import SchedulerDispatchDriver
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops import _scheduler_verify_primary_emptiness
from qqtools.plugins.qexp.agent.project_io.protocol import PROJECT_IO_PROTOCOL_VERSION, ProjectIORequest
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.executor import Executor as JobExecutor
from qqtools.plugins.qexp.runtime.paths import ready_state_path, shared_paths
from qqtools.plugins.qexp.runtime.project_activation import publish_project_activation
from qqtools.plugins.qexp.runtime.project_format import (
    RANKED_QUEUE_CAPABILITY,
    TASK_EVENTS_CAPABILITY,
    project_id,
    schema_version_path,
)
from qqtools.plugins.qexp.runtime.rank_authority import initialize_rank_authority
from qqtools.plugins.qexp.runtime.ready.traversal import load_ready_cursor
from qqtools.plugins.qexp.runtime.ready_v3 import (
    ensure_ready_v3_initialized,
    has_dirty_markers,
    ready_v3_state_path,
    rebuild_ready_v3,
    write_dirty_marker,
)
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.submission import submit_specs
from qqtools.plugins.qexp.runtime.tasks import save_task
from qqtools.plugins.qexp.runtime.work_budget import (
    RuntimeDiagnostics,
    SliceBudget,
    WorkBudgetPolicy,
    activate_diagnostics,
)
from qqtools.plugins.qexp.scheduling import ranked_dispatch as ranked_dispatch_module
from qqtools.plugins.qexp.scheduling.ranked_dispatch import (
    observe_ranked_candidate,
    probe_ranked_primary_demand,
    probe_ranked_quiescence,
    verify_ranked_primary_emptiness,
)
from tests.helpers.qexp.resources import track_and_shutdown_project_io_executors
from tests.helpers.qexp.worker_diagnostics import describe_project_io_workers

pytestmark = [pytest.mark.integration, pytest.mark.qexp_fast_io]


@pytest.fixture(autouse=True)
def _cleanup_executors(monkeypatch: pytest.MonkeyPatch):
    yield from track_and_shutdown_project_io_executors(monkeypatch)


def _register_project(tmp_path: Path, name: str, runtime: MachineRuntime, *, ranked: bool = False):
    cfg = init_shared_root(tmp_path / name / ".qexp", "gpu-1", runtime_root=runtime.root)
    if ranked:
        schema_doc = read_json(schema_version_path(cfg))
        caps = list(schema_doc["schema"].get("required_capabilities") or [TASK_EVENTS_CAPABILITY])
        if RANKED_QUEUE_CAPABILITY not in caps:
            caps.append(RANKED_QUEUE_CAPABILITY)
        schema_doc["schema"]["required_capabilities"] = caps
        atomic_replace(schema_version_path(cfg), schema_doc)
        initialize_rank_authority(cfg, min_rank=0, max_rank=0, revision=1)
        ensure_ready_v3_initialized(cfg)
        publish_project_activation(cfg, "ranked_queue_initialized")
    binding = runtime.add_binding(cfg.shared_root, cfg.machine_name)
    revision, bindings = runtime.load_registry()
    return cfg, binding, revision, bindings


def _advance_until_validated(controller: ProjectIOController, bindings, revision: int) -> None:
    target_ids = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        validated = controller.advance_binding_validation(bindings, revision)
        if target_ids.issubset(validated):
            return
        time.sleep(0.02)
    raise AssertionError(f"bindings did not validate: {describe_project_io_workers(controller.executor)}")


def _observe_working_set_activation(
    runtime: MachineRuntime, controller: ProjectIOController, bindings, revision: int
) -> None:
    runtime.working_set.reconcile(bindings, revision=revision)
    selected = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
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


def _collect_observations_for_all(
    controller: ProjectIOController,
    bindings,
    revision: int,
    *,
    lane: str = "gpu",
    admission_role: str = "primary",
    free_capacity: int = 2,
) -> dict[str, dict]:
    collected: dict[str, dict] = {}
    target_ids = {b.project_id for b in bindings}
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        batch = controller.advance_scheduler_observations(
            bindings,
            revision,
            lane=lane,
            admission_role=admission_role,
            free_capacity=free_capacity,
        )
        for pid, ev in batch.items():
            collected[pid] = dict(ev)
        if target_ids.issubset(collected):
            return collected
        time.sleep(0.02)
    raise AssertionError(
        f"only observed {set(collected)} of {target_ids}: {describe_project_io_workers(controller.executor)}"
    )


def test_p1_1_mixed_project_dirty_ranked_observation_preserves_legacy_cursor_commits_and_dispatch(
    tmp_path: Path,
) -> None:
    """P1-1: Dirty ranked observation (ready_v3_dirty) on a mixed-Project machine never breaks legacy cursor_v1."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")

    legacy_cfg, legacy_binding, _rev, _ = _register_project(tmp_path, "legacy-proj", runtime, ranked=False)
    ranked_cfg, ranked_binding, revision, bindings = _register_project(tmp_path, "ranked-proj", runtime, ranked=True)

    # Create a cancelled/ineligible legacy task or CPU-only task so legacy GPU scan traverses and advances its cursor
    submit(legacy_cfg, ["echo", "cpu-work"], working_dir=tmp_path, requested_gpus=0, requested_cpus=1)

    # Stage a real dirty marker on the ranked Project so _scheduler_observe returns outcome="none", reason="ready_v3_dirty"
    ranked_sub = submit_specs(
        ranked_cfg,
        [{"command": ["echo", "ranked-q"], "working_directory": str(tmp_path), "requested_gpus": 1}],
    )
    write_dirty_marker(
        ranked_cfg,
        task_ids=[ranked_sub[0].task_id],
        old_bucket_keys=[],
        new_bucket_keys=[],
        expected_ready_gen={ranked_sub[0].task_id: 1},
    )
    assert has_dirty_markers(ranked_cfg) is True

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    try:
        _advance_until_validated(controller, bindings, revision)
        _observe_working_set_activation(runtime, controller, bindings, revision)

        observed = _collect_observations_for_all(
            controller,
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            free_capacity=2,
        )
        assert observed[ranked_binding.project_id]["outcome"] == "none"
        assert observed[ranked_binding.project_id]["reason"] == "ready_v3_dirty"
        assert observed[legacy_binding.project_id]["outcome"] == "none"
        assert observed[legacy_binding.project_id]["reason"] == "no_candidate"

        # Forward ALL outcome="none" observations (exact dispatch_loop.py behavior!) into advance_scheduler_cursor_commits
        empty_scans = {pid: ev for pid, ev in observed.items() if ev["outcome"] == "none"}
        assert set(empty_scans) == {ranked_binding.project_id, legacy_binding.project_id}

        # Must NOT raise ValueError, must schedule ready_index repair for ranked, and must commit legacy cursor!
        controller.advance_scheduler_cursor_commits(
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            observations=empty_scans,
        )

        driver = controller._scheduler_driver
        assert any(ident.project_id == ranked_binding.project_id for ident in driver.ready_index_build_policy.needed)

        committed = {}
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            committed = controller.advance_scheduler_cursor_commits(
                bindings,
                revision,
                lane="gpu",
                admission_role="primary",
                observations={},
            )
            if legacy_binding.project_id in committed:
                break
            time.sleep(0.02)
        else:
            raise AssertionError("healthy legacy cursor commit did not complete")

        assert ranked_binding.project_id not in committed
        expected_home = observed[legacy_binding.project_id]["cursor"]["routes"]["home"]["next"]
        saved_cursor = load_ready_cursor(
            legacy_cfg,
            observed[legacy_binding.project_id]["cursor"]["namespace"],
            "home",
        )
        assert {
            "catalog_page": saved_cursor.catalog_page,
            "partition": saved_cursor.partition,
            "after_name": saved_cursor.after_name,
            "revision": saved_cursor.revision,
        } == expected_home

        # Unobserved/forged dirty observation is STILL rejected by provenance checking
        with pytest.raises(ValueError, match="not produced"):
            controller.advance_scheduler_cursor_commits(
                bindings,
                revision,
                lane="gpu",
                admission_role="primary",
                observations={ranked_binding.project_id: observed[ranked_binding.project_id]},
            )

        # Also exercise a full dispatch_machine_cycle_locked pass with a dirty ranked project + runnable legacy GPU task
        write_dirty_marker(
            ranked_cfg,
            task_ids=[ranked_sub[0].task_id],
            old_bucket_keys=[],
            new_bucket_keys=[],
            expected_ready_gen={ranked_sub[0].task_id: 1},
            op_id="dirty_cycle_check",
        )
        legacy_gpu_task = submit(legacy_cfg, ["echo", "legacy-gpu"], working_dir=tmp_path, requested_gpus=1)
        diagnostics = RuntimeDiagnostics()
        with activate_diagnostics(diagnostics):
            for _ in range(6):
                dispatch_machine_cycle_locked(runtime, available_gpus=[0], executor=JobExecutor(), supervise=False)
                time.sleep(0.03)
        snap = diagnostics.snapshot()
        assert snap["counters"].get("scheduler.isolated.gpu.advance_failed", 0) == 0
        assert legacy_gpu_task.task_id
    finally:
        if coordinator := getattr(runtime, "attempt_supervision_coordinator", None):
            coordinator.close()
        executor.shutdown()


def test_p0_5_driver_accepts_ready_index_inactive_ranked_observation_cleanly(tmp_path: Path) -> None:
    """P0-5: Ranked ready_v3 in rebuilding/inactive state produces ready_index_inactive accepted by driver."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")

    legacy_cfg, legacy_binding, _rev, _ = _register_project(tmp_path, "legacy-p05", runtime, ranked=False)
    ranked_cfg, ranked_binding, revision, bindings = _register_project(tmp_path, "ranked-p05", runtime, ranked=True)
    assert legacy_cfg is not None

    # Simulate interrupted rebuild leaving ready_v3/state.json in state="rebuilding" with no dirty markers
    state_doc = read_json(ready_v3_state_path(ranked_cfg.shared_root))
    state_doc["ready_v3"]["state"] = "rebuilding"
    atomic_replace(ready_v3_state_path(ranked_cfg.shared_root), state_doc)

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    try:
        _advance_until_validated(controller, bindings, revision)
        _observe_working_set_activation(runtime, controller, bindings, revision)

        observed = _collect_observations_for_all(
            controller,
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            free_capacity=2,
        )
        ranked_ev = observed[ranked_binding.project_id]
        assert ranked_ev["scheduling_model"] == "ranked_queue_v1"
        assert ranked_ev["outcome"] == "none"
        assert ranked_ev["reason"] == "ready_index_inactive"

        # 1. Static empty-observation validator accepts ready_index_inactive
        SchedulerDispatchDriver.validate_empty_observation(
            ranked_binding.project_id,
            ranked_ev,
            "gpu",
            "primary",
        )

        # 2. advance_scheduler_claims observation validation set accepts ready_index_inactive without ValueError
        claim_res = controller.advance_scheduler_claims(
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            observations={ranked_binding.project_id: ranked_ev},
            available_gpu_ids=[0, 1],
            available_cpu_slots=4,
        )
        assert claim_res == {}

        # 3. advance_scheduler_cursor_commits accepts mixed {ranked: ready_index_inactive, legacy: no_candidate}
        controller.advance_scheduler_cursor_commits(
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            observations={
                ranked_binding.project_id: ranked_ev,
                legacy_binding.project_id: observed[legacy_binding.project_id],
            },
        )
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            done = controller.advance_scheduler_cursor_commits(
                bindings,
                revision,
                lane="gpu",
                admission_role="primary",
                observations={},
            )
            if legacy_binding.project_id in done:
                break
            time.sleep(0.02)
        else:
            raise AssertionError("legacy cursor commit did not finish alongside ranked ready_index_inactive")
    finally:
        executor.shutdown()


def test_p0_8_missing_or_unreadable_group_fails_closed_in_primary_and_quiescence_probes(tmp_path: Path) -> None:
    """P0-8: Missing, corrupt, or unreadable Group fails closed ('unresolved' / 'pending'), never certifying absence."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, _binding, _rev, _bindings = _register_project(tmp_path, "ranked-p08", runtime, ranked=True)

    create_group(cfg, "grp-alpha")
    change_worker(cfg, "grp-alpha", "gpu-1", "set", role="primary")

    spec = TaskSpec(command=["echo", "grp"], working_directory=str(tmp_path), requested_gpus=1)
    t_grp = TaskRecord.new_ranked(
        task_id="task_grp_1",
        machine="gpu-1",
        spec=spec,
        queue_rank=1,
        group_name="grp-alpha",
        placement_mode="group",
    )
    t_grp.ready_generation = 1
    save_task(cfg, t_grp)
    rebuild_ready_v3(cfg)

    # Sanity check while Group is healthy: primary demand is runnable_now, quiescence is active
    assert (
        probe_ranked_primary_demand(cfg, machine_name="gpu-1", lane="gpu", visible_capacity=4, free_capacity=4)[
            "demand"
        ]
        == "runnable_now"
    )
    assert probe_ranked_quiescence(cfg, machine_name="gpu-1", operation_kind="quiescence_probe")["state"] == "active"

    # Also capture a valid emptiness witness after completing the task so we test empty-bucket Group owner too
    t_grp.state["projection"] = "succeeded"
    save_task(cfg, t_grp)
    rebuild_ready_v3(cfg)
    healthy_empty = probe_ranked_primary_demand(
        cfg, machine_name="gpu-1", lane="gpu", visible_capacity=4, free_capacity=4
    )
    assert healthy_empty["demand"] == "no_primary_demand"
    valid_witness = healthy_empty["emptiness_witness"]
    assert valid_witness is not None
    assert verify_ranked_primary_emptiness(cfg, valid_witness) is True

    # Re-queue task_grp_1 so live queued grouped demand exists when Group metadata fails
    t_grp.state["projection"] = "queued"
    t_grp.ready_generation = 2
    save_task(cfg, t_grp)
    rebuild_ready_v3(cfg)

    # Case A: Injected transient OSError on read_group (both ranked_dispatch & group_namespace boundaries)
    for target_attr in (
        "qqtools.plugins.qexp.scheduling.ranked_dispatch.read_group",
        "qqtools.plugins.qexp.runtime.group_namespace.read_group",
    ):
        with patch(target_attr, side_effect=OSError("transient NFS group read failure")):
            pd_err = probe_ranked_primary_demand(
                cfg, machine_name="gpu-1", lane="gpu", visible_capacity=4, free_capacity=4
            )
            assert pd_err["demand"] == "unresolved"
            assert pd_err["emptiness_witness"] is None

            for op_kind in ("quiescence_probe", "idle_job_probe", "scheduling_readiness_publish"):
                q_err = probe_ranked_quiescence(
                    cfg, machine_name="gpu-1", operation_kind=op_kind, gpu_capacity=4, cpu_capacity=4
                )
                assert q_err["state"] == "pending"
                assert q_err["witness"] is None

            obs_err = observe_ranked_candidate(
                cfg, machine_name="gpu-1", lane="gpu", admission_role="primary", free_capacity=4
            )
            assert obs_err["outcome"] == "none"
            assert obs_err["reason"] == "candidate_unresolved"

    # Case B: Corrupt Group JSON on disk (raises GroupPublicationUnavailable / RuntimeError inside read_group)
    group_file = cfg.shared_root / "groups-v2" / "grp-alpha.json"
    saved_group_bytes = group_file.read_bytes()
    group_file.write_text("{corrupt-group-json", encoding="utf-8")
    try:
        pd_corrupt = probe_ranked_primary_demand(
            cfg, machine_name="gpu-1", lane="gpu", visible_capacity=4, free_capacity=4
        )
        assert pd_corrupt["demand"] == "unresolved"
        assert pd_corrupt["emptiness_witness"] is None
        assert (
            probe_ranked_quiescence(cfg, machine_name="gpu-1", operation_kind="quiescence_probe")["state"] == "pending"
        )
        assert verify_ranked_primary_emptiness(cfg, valid_witness) is False
        assert (
            observe_ranked_candidate(cfg, machine_name="gpu-1", lane="gpu", admission_role="primary", free_capacity=4)[
                "reason"
            ]
            == "candidate_unresolved"
        )
    finally:
        group_file.write_bytes(saved_group_bytes)

    # Case C: Missing Group file on disk (both with live queued task AND with empty-bucket Group owner in owners.json)
    group_file.unlink()
    try:
        pd_missing = probe_ranked_primary_demand(
            cfg, machine_name="gpu-1", lane="gpu", visible_capacity=4, free_capacity=4
        )
        assert pd_missing["demand"] == "unresolved"
        assert pd_missing["emptiness_witness"] is None

        for op_kind in ("quiescence_probe", "idle_job_probe", "scheduling_readiness_publish"):
            q_missing = probe_ranked_quiescence(
                cfg, machine_name="gpu-1", operation_kind=op_kind, gpu_capacity=4, cpu_capacity=4
            )
            assert q_missing["state"] == "pending"
            assert q_missing["witness"] is None

        assert verify_ranked_primary_emptiness(cfg, valid_witness) is False
        assert (
            observe_ranked_candidate(cfg, machine_name="gpu-1", lane="gpu", admission_role="primary", free_capacity=4)[
                "reason"
            ]
            == "candidate_unresolved"
        )
    finally:
        group_file.write_bytes(saved_group_bytes)


def test_p1_8_slice_budget_bounds_group_witness_and_cached_dependency_cleanup_checks(tmp_path: Path) -> None:
    """P1-8: Group witness construction, emptiness verification, and cached dependency cleanup checks honor SliceBudget."""
    runtime = MachineRuntime(tmp_path / "machine")
    initialize_machine(runtime, "gpu-1")
    cfg, _binding, _rev, _bindings = _register_project(tmp_path, "ranked-p18", runtime, ranked=True)

    # 1. Create 72 active Groups registered in ready_v3 owners.json
    spec_1g = TaskSpec(command=["echo", "g"], working_directory=str(tmp_path), requested_gpus=1)
    for idx in range(72):
        gname = f"grp-{idx:02d}"
        create_group(cfg, gname)
        change_worker(cfg, gname, "gpu-1", "set", role="primary")
        t_tmp = TaskRecord.new_ranked(
            task_id=f"seed_{idx:02d}",
            machine="gpu-1",
            spec=spec_1g,
            queue_rank=idx + 1,
            group_name=gname,
            placement_mode="group",
        )
        t_tmp.state["projection"] = "queued"
        t_tmp.ready_generation = 1
        save_task(cfg, t_tmp)
    rebuild_ready_v3(cfg)
    # Mark all 72 seed tasks succeeded so 72 group owners remain in ready_v3 with stale entries
    for idx in range(72):
        t_done = TaskRecord.new_ranked(
            task_id=f"seed_{idx:02d}",
            machine="gpu-1",
            spec=spec_1g,
            queue_rank=idx + 1,
            group_name=f"grp-{idx:02d}",
            placement_mode="group",
        )
        t_done.state["projection"] = "succeeded"
        t_done.ready_generation = 2
        save_task(cfg, t_done)

    # Full-budget emptiness witness for verification benchmark (72 stale entries across 2 default 64-eval slices)
    full_empty = probe_ranked_primary_demand(cfg, machine_name="gpu-1", lane="gpu", visible_capacity=4, free_capacity=4)
    if full_empty["demand"] == "unresolved" and full_empty["probe_state"] is not None:
        full_empty = probe_ranked_primary_demand(
            cfg,
            machine_name="gpu-1",
            lane="gpu",
            visible_capacity=4,
            free_capacity=4,
            probe_state=full_empty["probe_state"],
        )
    assert full_empty["demand"] == "no_primary_demand"
    emptiness_witness = full_empty["emptiness_witness"]
    assert emptiness_witness is not None

    # Tight budget (operation_hard_limit=16 < 72 groups): witness construction & verification MUST NOT exceed 16 ops!
    tight_verify_budget = SliceBudget(
        policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=16, soft_deadline_ms=5_000)
    )
    assert verify_ranked_primary_emptiness(cfg, emptiness_witness, budget=tight_verify_budget) is False
    assert tight_verify_budget.operations_used <= 16

    # _scheduler_verify_primary_emptiness RPC handler bounds multi-target verification under SliceBudget
    verify_req = ProjectIORequest(
        protocol_version=PROJECT_IO_PROTOCOL_VERSION,
        runtime_id="0" * 64,
        executor_epoch="1" * 32,
        request_id="2" * 32,
        operation_kind="scheduler_verify_primary_emptiness",
        project_id=project_id(cfg.shared_root),
        canonical_shared_root=str(cfg.shared_root),
        registration_generation="gen-1",
        registry_revision=1,
        source_revisions={},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters={
            "lane": "gpu",
            "round_id": "3" * 32,
            "targets": [
                {
                    "project_id": project_id(cfg.shared_root),
                    "shared_root": str(cfg.shared_root),
                    "machine_name": "gpu-1",
                    **{
                        k: emptiness_witness[k]
                        for k in (
                            "scheduling_model",
                            "index_revision",
                            "rebuild_generation",
                            "owners_revision",
                            "owners_digest",
                            "groups_digest",
                            "activation_epoch",
                            "activation_sequence",
                        )
                    },
                }
            ],
        },
    )
    with patch(
        "qqtools.plugins.qexp.agent.project_io.handlers.scheduler_ops._probe_slice_budget",
        return_value=SliceBudget(
            policy=WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=16, soft_deadline_ms=5_000)
        ),
    ):
        rpc_res = _scheduler_verify_primary_emptiness(verify_req)
    assert rpc_res == {"verified_project_ids": [], "stale_project_ids": [project_id(cfg.shared_root)]}

    # Multi-slice probe_ranked_primary_demand and probe_ranked_quiescence converge across tight-budget slices (48 < 72)
    ps = None
    final_demand = None
    for _ in range(30):
        b_step = SliceBudget(
            policy=WorkBudgetPolicy(record_hard_limit=16, operation_hard_limit=48, soft_deadline_ms=5_000)
        )
        step = probe_ranked_primary_demand(
            cfg,
            machine_name="gpu-1",
            lane="gpu",
            visible_capacity=4,
            free_capacity=4,
            probe_state=ps,
            budget=b_step,
        )
        assert b_step.operations_used <= 48
        if step["demand"] == "no_primary_demand":
            final_demand = step["demand"]
            break
        assert step["demand"] == "unresolved"
        ps = step["probe_state"]
        assert ps is not None
    assert final_demand == "no_primary_demand"

    q_cont = None
    final_q = None
    for _ in range(40):
        b_q = SliceBudget(
            policy=WorkBudgetPolicy(record_hard_limit=16, operation_hard_limit=48, soft_deadline_ms=5_000)
        )
        q_step = probe_ranked_quiescence(
            cfg,
            machine_name="gpu-1",
            operation_kind="quiescence_probe",
            continuation=q_cont,
            budget=b_q,
        )
        assert b_q.operations_used <= 48
        if q_step["state"] == "quiescent":
            final_q = q_step["state"]
            break
        assert q_step["state"] == "pending"
        q_cont = q_step["continuation"]
        assert q_cont is not None
    assert final_q == "quiescent"

    # 2. Cached dependency cleanup checks: 15 succeeded prerequisites shared across 12 candidate Tasks (180 edges)
    cfg_deps, _, _, _ = _register_project(tmp_path, "ranked-deps-p18", runtime, ranked=True)
    tasks_dir = shared_paths(cfg_deps.shared_root)["tasks"]
    tasks_dir.mkdir(parents=True, exist_ok=True)
    dep_ids: list[str] = []
    for i in range(15):
        did = f"shared_dep_{i:02d}"
        dep_ids.append(did)
        drec = TaskRecord.new_ranked(task_id=did, machine="gpu-1", spec=spec_1g, queue_rank=-100 + i)
        drec.state["projection"] = "succeeded"
        (tasks_dir / f"{did}.json").write_text(json.dumps(drec.to_dict()), encoding="utf-8")

    # 12 candidate tasks each requesting 8 GPUs (> visible_capacity=4 so primary probe evaluates all 12!)
    spec_8g = TaskSpec(command=["echo", "8g"], working_directory=str(tmp_path), requested_gpus=8)
    for c_idx in range(12):
        ctask = TaskRecord.new_ranked(
            task_id=f"cand_shared_{c_idx:02d}",
            machine="gpu-1",
            spec=spec_8g,
            queue_rank=100 + c_idx,
            depends_on_task_ids=dep_ids,
        )
        ctask.ready_generation = 1
        save_task(cfg_deps, ctask)
    rebuild_ready_v3(cfg_deps)

    real_op_exists = ranked_dispatch_module.operation_exists
    cleanup_calls: list[str] = []

    def counted_op_exists(c: object, kind: str, op_id: str) -> bool:
        if kind == "cleanup":
            cleanup_calls.append(op_id)
        return real_op_exists(c, kind, op_id)

    full_dep_budget = SliceBudget(
        policy=WorkBudgetPolicy(record_hard_limit=64, operation_hard_limit=256, soft_deadline_ms=5_000)
    )
    with patch.object(ranked_dispatch_module, "operation_exists", side_effect=counted_op_exists):
        dep_res = probe_ranked_primary_demand(
            cfg_deps,
            machine_name="gpu-1",
            lane="gpu",
            visible_capacity=4,
            free_capacity=2,
            budget=full_dep_budget,
        )
    assert dep_res["demand"] == "no_primary_demand"
    assert dep_res["emptiness_witness"]["min_exceeded_visible_needed"] == 8
    # Each unique prerequisite's cleanup file is checked AT MOST ONCE (15 calls, NOT 12 * 15 = 180 uncharged calls!)
    assert len(cleanup_calls) == 15
    # Both load_task (15) and operation_exists (15) were charged to SliceBudget (>= 30 dependency ops + scan ops)
    assert full_dep_budget.operations_used >= 12 + 30
    assert full_dep_budget.operations_used <= 256

    # Under a tight 20-op SliceBudget, dependency + cleanup checks pause mid-list without exceeding 20 ops
    cleanup_calls.clear()
    tight_dep_budget = SliceBudget(
        policy=WorkBudgetPolicy(record_hard_limit=16, operation_hard_limit=20, soft_deadline_ms=5_000)
    )
    with patch.object(ranked_dispatch_module, "operation_exists", side_effect=counted_op_exists):
        partial_dep = probe_ranked_primary_demand(
            cfg_deps,
            machine_name="gpu-1",
            lane="gpu",
            visible_capacity=4,
            free_capacity=2,
            budget=tight_dep_budget,
        )
    assert partial_dep["demand"] == "unresolved"
    assert partial_dep["probe_state"] is not None
    assert tight_dep_budget.operations_used <= 20
    assert len(cleanup_calls) < 15


def test_p1_7_production_dispatch_compacts_stale_entries_without_blocking_observation(tmp_path: Path) -> None:
    """P1-7: >16 stale entries trigger compaction_needed -> ProjectIOController compacts without blocking observations."""
    runtime = MachineRuntime(tmp_path / "rt-p17-prod")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    cfg, binding, revision, bindings = _register_project(tmp_path, "ranked-comp-prod", runtime, ranked=True)
    spec_1g = TaskSpec(command=["echo", "p17"], working_directory=str(tmp_path), requested_gpus=1)
    stale_ids: list[str] = []
    for i in range(18):
        tid = f"prod_stale_{i:02d}"
        stale_ids.append(tid)
        t = TaskRecord.new_ranked(task_id=tid, machine="gpu-1", spec=spec_1g, queue_rank=i + 1)
        t.ready_generation = 1
        save_task(cfg, t)
    live = TaskRecord.new_ranked(task_id="prod_live", machine="gpu-1", spec=spec_1g, queue_rank=100)
    live.ready_generation = 1
    save_task(cfg, live)
    rebuild_ready_v3(cfg)

    # Remove the first 18 tasks on disk so ready_v3 bucket has >16 stale entries
    for tid in stale_ids:
        (shared_paths(cfg.shared_root)["tasks"] / f"{tid}.json").unlink()

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    try:
        _advance_until_validated(controller, bindings, revision)
        _observe_working_set_activation(runtime, controller, bindings, revision)

        # Drive scheduler_observe through real ProjectIOController until observation completes
        observations = _collect_observations_for_all(
            controller,
            bindings,
            revision,
            lane="gpu",
            admission_role="primary",
            free_capacity=1,
        )
        obs = observations[binding.project_id]
        assert obs["outcome"] == "candidate"
        assert obs["candidate"]["task_id"] == "prod_live"
        assert obs["witness"].get("compaction_needed") is True

        ident = controller._services.binding_identity(binding, revision, controller._services.observed_executor_epoch)
        assert ident is not None
        # Must NOT mark the index inactive or block subsequent observe/quiescence!
        assert ident not in controller._ready_index_build_policy.needed
        assert ident in controller._ready_index_build_policy.compaction_needed
        assert (ident, "scheduler_observe", "gpu", "primary") in controller._scheduler_driver.observations

        # Production advance_scheduler_ready_index_builds(observed_only=True) compacts stale prefix in the background!
        completions: dict = {}
        for _ in range(50):
            completions = controller.advance_scheduler_ready_index_builds(bindings, revision, observed_only=True)
            if binding.project_id in completions:
                break
            time.sleep(0.02)
        assert completions[binding.project_id]["state"] == "active"
        assert ident not in controller._ready_index_build_policy.compaction_needed
    finally:
        executor.shutdown()

    # Verify ready_v3 page was actually compacted to only [prod_live]!
    from qqtools.plugins.qexp.runtime.ready_v3 import read_bucket_page, read_owner_manifest

    rev = read_owner_manifest(cfg.shared_root, "machine.gpu-1", require_present=True)["buckets"]["pin.gpu-1.gpu.1"][
        "revision"
    ]
    entries = read_bucket_page(cfg.shared_root, "machine.gpu-1", "pin.gpu-1.gpu.1", 0, expected_revision=rev)
    assert [e.task_id for e in entries] == ["prod_live"]


def test_p0_compaction_signal_preserves_primary_probe_quiescence_and_sibling_lane(tmp_path: Path) -> None:
    """Empty queue with >16 stale GPU entries must not break primary_probe, quiescence, or sibling compaction state."""
    runtime = MachineRuntime(tmp_path / "rt-p0-comp-signal")
    initialize_machine(runtime, "gpu-1", agent_mode="daemon")
    cfg, binding, revision, bindings = _register_project(tmp_path, "ranked-comp-empty", runtime, ranked=True)
    spec_1g = TaskSpec(command=["echo", "empty"], working_directory=str(tmp_path), requested_gpus=1)
    stale_ids: list[str] = []
    for i in range(18):
        tid = f"empty_stale_{i:02d}"
        stale_ids.append(tid)
        t = TaskRecord.new_ranked(task_id=tid, machine="gpu-1", spec=spec_1g, queue_rank=i + 1)
        t.ready_generation = 1
        save_task(cfg, t)
    rebuild_ready_v3(cfg)

    for tid in stale_ids:
        (shared_paths(cfg.shared_root)["tasks"] / f"{tid}.json").unlink()

    # Quiescence must certify "quiescent" even when stale GPU prefix > 16 and CPU lane has 0 stale entries.
    q_res = probe_ranked_quiescence(
        cfg,
        machine_name="gpu-1",
        operation_kind="idle_job_probe",
        gpu_capacity=2,
        cpu_capacity=2,
    )
    assert q_res["state"] == "quiescent"
    assert q_res["witness"] is not None
    assert "compaction_needed" not in q_res["witness"]

    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    controller = ProjectIOController(runtime, executor)
    runtime.project_io_executor = executor
    runtime.project_io_controller = controller
    try:
        _advance_until_validated(controller, bindings, revision)
        _observe_working_set_activation(runtime, controller, bindings, revision)

        # 1. GPU primary observation signals compaction_needed without poisoning witness for other callers.
        gpu_obs = _collect_observations_for_all(
            controller, bindings, revision, lane="gpu", admission_role="primary", free_capacity=1
        )[binding.project_id]
        assert gpu_obs["outcome"] == "none"
        assert gpu_obs["reason"] == "no_candidate"
        assert gpu_obs["witness"].get("compaction_needed") is True

        ident = controller._services.binding_identity(binding, revision, controller._services.observed_executor_epoch)
        assert ident is not None
        assert ident in controller._ready_index_build_policy.compaction_needed

        # 2. Sibling (cpu, primary) observation with 0 stale entries must NOT clear GPU's pending compaction.
        cpu_obs = _collect_observations_for_all(
            controller, bindings, revision, lane="cpu", admission_role="primary", free_capacity=2
        )[binding.project_id]
        assert cpu_obs["outcome"] == "none"
        assert "compaction_needed" not in cpu_obs["witness"]
        assert ident in controller._ready_index_build_policy.compaction_needed

        # 3. Real issue_borrow_admission / scheduler_primary_probe over ProjectIOExecutor must succeed without ValueError.
        grant = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            with controller.admission_turn():
                grant = controller.issue_borrow_admission(
                    bindings, revision, lane="gpu", visible_capacity=2, free_capacity=1
                )
            if grant is not None:
                break
            time.sleep(0.02)
        assert grant is not None

        # 4. Background compaction runs cleanly and clears compaction_needed upon completion.
        completions: dict = {}
        for _ in range(50):
            completions = controller.advance_scheduler_ready_index_builds(bindings, revision, observed_only=True)
            if binding.project_id in completions:
                break
            time.sleep(0.02)
        assert completions[binding.project_id]["state"] == "active"
        assert ident not in controller._ready_index_build_policy.compaction_needed
    finally:
        executor.shutdown()

    from qqtools.plugins.qexp.runtime.ready_v3 import read_bucket_page, read_owner_manifest

    manifest = read_owner_manifest(cfg.shared_root, "machine.gpu-1", require_present=True)
    bucket_meta = manifest["buckets"].get("pin.gpu-1.gpu.1")
    if bucket_meta is not None:
        assert (
            read_bucket_page(
                cfg.shared_root, "machine.gpu-1", "pin.gpu-1.gpu.1", 0, expected_revision=bucket_meta["revision"]
            )
            == []
        )
