"""Unit and syscall-count tests for qexp syscall reduction Phase 2."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from qqtools.plugins.qexp import init_shared_root, submit
from qqtools.plugins.qexp.agent.bindings import ProjectBinding
from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.project_io import fence as fence_module
from qqtools.plugins.qexp.agent.project_io.handlers import machine_ops, scheduler_ops
from qqtools.plugins.qexp.agent.project_io.protocol import ProjectIOEpoch, ProjectIORequest
from qqtools.plugins.qexp.agent.setup import initialize_machine
from qqtools.plugins.qexp.commands.group import change_worker, create_group
from qqtools.plugins.qexp.commands.task import retry
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.infrastructure.clock import ClockObservation
from qqtools.plugins.qexp.layout import load_machine_registration, save_machine_registration
from qqtools.plugins.qexp.runtime import lease, store
from qqtools.plugins.qexp.runtime.availability import transitions as availability_transitions
from qqtools.plugins.qexp.runtime.paths import local_paths, machine_project_paths, machine_registration_path
from qqtools.plugins.qexp.runtime.ready import (
    ReadyMarkerRef,
    advance_ready_index_build,
    delete_ready_marker,
    primary_candidates,
    read_ready_index_status,
    repair_ready_index,
    routes,
)
from qqtools.plugins.qexp.runtime.ready import state as ready_state
from qqtools.plugins.qexp.runtime.ready.diagnostics import build_diagnostic
from qqtools.plugins.qexp.runtime.ready.index import batch_stage_new_tasks
from qqtools.plugins.qexp.runtime.records import TaskRecord, TaskSpec, utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import reserve
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling import project_io_transitions
from qqtools.plugins.qexp.scheduling.offline_authority import fail_attempt
from tests.helpers.qexp.scheduling import claim_task


def _make_healthy_clock_health(runtime_root: Path, project_id: str) -> None:
    project_root = machine_project_paths(runtime_root, project_id)["root"]
    clock_path = local_paths(project_root)["clock_health"]
    observation = ClockObservation(
        observation_id=uuid.uuid4().hex,
        provider="chrony",
        observed_at=utc_now(),
        monotonic_observed_at=time.monotonic(),
        boot_id=lease._boot_id(),
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.001,
    )
    store.atomic_replace(
        clock_path,
        {
            "clock_capability": {
                "status": "healthy",
                "reason": "healthy",
                "providers": ["chrony"],
                "checked_at": utc_now(),
                "observation": observation.to_dict(),
            }
        },
    )


def _setup_registered_project(tmp_path: Path, *, machine_name: str = "gpu-1"):
    runtime = MachineRuntime(tmp_path / "runtime")
    initialize_machine(runtime, machine_name)
    cfg = init_shared_root(tmp_path / ".qexp", machine_name, runtime_root=runtime.root)
    binding = runtime.add_binding(cfg.shared_root, machine_name)
    revision, _ = runtime.load_registry()
    _make_healthy_clock_health(runtime.root, binding.project_id)
    project_cfg = RootConfig.from_canonical_paths(
        cfg.shared_root,
        cfg.project_root,
        cfg.machine_name,
        machine_project_paths(runtime.root, binding.project_id)["root"],
    )
    return runtime, project_cfg, binding, revision


def _make_request(
    binding: ProjectBinding,
    revision: int,
    *,
    operation_kind: str = "scheduler_claim",
    parameters: dict | None = None,
    source_revisions: dict | None = None,
) -> ProjectIORequest:
    return ProjectIORequest(
        protocol_version=1,
        runtime_id=binding.runtime_instance_id,
        executor_epoch="a" * 32,
        request_id=uuid.uuid4().hex,
        operation_kind=operation_kind,
        project_id=binding.project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=binding.registration_generation,
        registry_revision=revision,
        source_revisions=source_revisions or {},
        provisional_offer_id=None,
        prepared_at=utc_now(),
        parameters=parameters or {"machine_name": binding.machine_name},
    )


def _write_active_epoch(paths: dict[str, Path], runtime_id: str, epoch: str = "a" * 32) -> None:
    store.atomic_replace(
        paths["project_io_epoch"],
        ProjectIOEpoch(
            protocol_version=1,
            runtime_id=runtime_id,
            executor_epoch=epoch,
            active=True,
            completion_sequence=0,
            created_at=utc_now(),
        ).to_dict(),
    )


def test_delete_ready_marker_coalesces_allocator_writes_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "grp")
    change_worker(cfg, "grp", "gpu-1", "set", role="primary")
    task_primary = submit(cfg, ["echo", "p"], group="grp")
    change_worker(cfg, "grp", "gpu-1", "set", role="borrow")
    task_borrow = submit(cfg, ["echo", "b"], group="grp")

    # Test primary marker deletion: 1 allocator read, 2 allocator writes, both advancing revision.
    change_worker(cfg, "grp", "gpu-1", "set", role="primary")
    from qqtools.plugins.qexp.runtime.ready import index as ready_index

    alloc_path = routes.allocator_path(cfg.shared_root, "home.gpu-1")
    alloc_reads = 0
    alloc_writes: list[tuple[int, str]] = []
    real_read_json = ready_index.read_json
    real_routes_read_json = routes.read_json
    real_replace = ready_index.atomic_replace

    def spy_read(path: Path):
        nonlocal alloc_reads
        if path == alloc_path:
            alloc_reads += 1
        return real_read_json(path)

    def spy_routes_read(path: Path):
        nonlocal alloc_reads
        if path == alloc_path:
            alloc_reads += 1
        return real_routes_read_json(path)

    def spy_replace(path: Path, value: dict, *args, **kwargs):
        if path == alloc_path:
            ctrl = value["ready_allocator"]
            alloc_writes.append((ctrl["revision"], ctrl["primary_state"]))
        return real_replace(path, value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ready_index, "read_json", spy_read)
        patch.setattr(routes, "read_json", spy_routes_read)
        patch.setattr(ready_index, "atomic_replace", spy_replace)
        assert delete_ready_marker(cfg, task_primary.task_id, task_primary.ready_generation) is True

    assert alloc_reads == 1
    assert len(alloc_writes) == 2
    assert alloc_writes[0][1] == "updating"
    assert alloc_writes[1][1] == "active"
    assert alloc_writes[1][0] == alloc_writes[0][0] + 1

    # Non-primary marker deletion: 1 allocator write.
    change_worker(cfg, "grp", "gpu-1", "set", role="borrow")
    alloc_writes.clear()
    with monkeypatch.context() as patch:
        patch.setattr(ready_index, "atomic_replace", spy_replace)
        assert delete_ready_marker(cfg, task_borrow.task_id, task_borrow.ready_generation) is True
    assert len(alloc_writes) == 1
    assert alloc_writes[0][1] == "active"

    # Simulated crash between Write #1 and Write #2 leaves primary_state="updating" and advances revision.
    change_worker(cfg, "grp", "gpu-1", "set", role="primary")
    task_crash = submit(cfg, ["echo", "crash"], group="grp")
    rev_before = routes.ready_index_route_revision(cfg, "home", primary_only=False)

    def crash_on_second_alloc(path: Path, value: dict, *args, **kwargs):
        if path == alloc_path and value["ready_allocator"]["primary_state"] == "active":
            raise OSError("simulated crash before Write #2")
        return real_replace(path, value, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ready_index, "atomic_replace", crash_on_second_alloc)
        with pytest.raises(OSError, match="simulated crash before Write #2"):
            delete_ready_marker(cfg, task_crash.task_id, task_crash.ready_generation)

    rev_mid = routes.ready_index_route_revision(cfg, "home", primary_only=False)
    assert rev_mid == rev_before + 1
    with pytest.raises(ValueError, match="ready allocator is unreadable"):
        routes.ready_index_route_revision(cfg, "home", primary_only=True)
    # Subsequent ready degradation + repair rebuild recovers cleanly.
    ready_state.mark_ready_index_degraded(
        cfg,
        build_diagnostic("build_invalid", stage="build_state", object_name="build"),
    )
    repaired = repair_ready_index(cfg)
    while repaired["state"] == "building":
        repaired = advance_ready_index_build(cfg)
    assert repaired["state"] == "active"
    assert routes.ready_index_route_revision(cfg, "home", primary_only=True) >= 0


def test_primary_candidates_targeted_removal_and_scope_transition_generation_bump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert hasattr(primary_candidates, "remove_candidate_from_all_routes_under_lock")
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    create_group(cfg, "grp")
    change_worker(cfg, "grp", "gpu-1", "set", role="primary")
    change_worker(cfg, "grp", "gpu-2", "add", role="primary")

    # Ensure home.* and shared.* candidate directories exist.
    home_route = primary_candidates.route_path(cfg, "home.gpu-1")
    shared_route_1 = primary_candidates.route_path(cfg, "shared.gpu-1")
    shared_route_2 = primary_candidates.route_path(cfg, "shared.gpu-2")
    for directory in (home_route, shared_route_1, shared_route_2):
        directory.mkdir(parents=True, exist_ok=True)

    home_ref = ReadyMarkerRef("task-h1", 1, "home", "gpu-1", "0000000000000001", 0, "task-h1.1.json")
    home_task = TaskRecord.new(
        task_id="task-h1",
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "h"], working_directory="/tmp", requested_gpus=1),
        group_name="grp",
    )
    home_task.ready_generation = 1
    with primary_candidates.projection_lock(cfg):
        scandir_calls = 0
        real_scandir = os.scandir

        def spy_scandir(p):
            nonlocal scandir_calls
            scandir_calls += 1
            return real_scandir(p)

        monkeypatch.setattr(primary_candidates.os, "scandir", spy_scandir)
        primary_candidates.sync_task_candidate_under_lock(cfg, home_task, home_ref)
        assert scandir_calls == 0
        assert (home_route / "task-h1.1.json").exists()
        primary_candidates.remove_candidate_for_reference_under_lock(cfg, home_ref)
        assert scandir_calls == 0
        assert not (home_route / "task-h1.1.json").exists()

    # Shared scope must never unlink/touch home.* directories and skips target routes in sync.
    shared_ref = ReadyMarkerRef("task-s1", 2, "shared", "gpu-1", "0000000000000001", 0, "task-s1.2.json")
    shared_task = TaskRecord.new(
        task_id="task-s1",
        machine="gpu-1",
        spec=TaskSpec(command=["echo", "s"], working_directory="/tmp", requested_gpus=1),
        group_name="grp",
    )
    shared_task.placement_runtime["queue_scope"] = "shared"
    shared_task.ready_generation = 2
    ghost_in_home = home_route / f"{shared_ref.identity}.json"
    ghost_in_home.write_text("{}", encoding="utf-8")
    with primary_candidates.projection_lock(cfg):
        primary_candidates.sync_task_candidate_under_lock(cfg, shared_task, shared_ref)
        assert (shared_route_1 / f"{shared_ref.identity}.json").exists()
        assert (shared_route_2 / f"{shared_ref.identity}.json").exists()
        primary_candidates.remove_candidate_for_reference_under_lock(cfg, shared_ref)
        assert not (shared_route_1 / f"{shared_ref.identity}.json").exists()
        assert not (shared_route_2 / f"{shared_ref.identity}.json").exists()
        # Home directory was never touched by shared-scope removal.
        assert ghost_in_home.exists()

    # Pin invariant: home <-> shared transitions bump ready_generation and identity == f"{task_id}.{generation}".
    t = submit(cfg, ["echo", "scope"], group="grp", sharing_mode="private")
    gen_home = t.ready_generation
    availability_transitions.apply_availability_transition(
        cfg,
        availability_transitions.AvailabilityTransitionRequest(
            action="share_now",
            task_id=t.task_id,
            helper_machines=["gpu-2"],
        ),
    )
    offered = load_task(cfg, t.task_id)
    assert offered.placement_runtime["queue_scope"] == "shared"
    assert offered.ready_generation == gen_home + 1

    # Retry reset from terminal/shared also bumps ready_generation and forces queue_scope="home".
    claim = claim_task(cfg, offered.task_id, [0])
    assert claim is not None
    assert fail_attempt(cfg, offered.task_id, claim.attempt_id, claim.current_fencing_token, "test_retry")
    retried = retry(cfg, t.task_id)
    assert retried.placement_runtime["queue_scope"] == "home"
    assert retried.ready_generation == gen_home + 2


def test_hot_ready_writers_skip_ensure_ready_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = init_shared_root(tmp_path / ".qexp", "gpu-1", runtime_root=tmp_path / "rt")
    monkeypatch.setattr(
        ready_state,
        "ensure_ready_layout",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("hot path must not call ensure_ready_layout")),
    )
    ref = routes.reserve_slot(cfg, "task-layout-1", 1, "home", "gpu-1")
    assert ref.task_id == "task-layout-1"
    with routes.primary_route_update_transaction(cfg, [("home", "gpu-1")]):
        pass
    batch_stage_new_tasks(cfg, [])


def test_scheduler_claim_single_lock_and_pre_lock_duplicate_race_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, cfg, binding, revision = _setup_registered_project(tmp_path)
    task = submit(cfg, ["echo", "claim"])
    stored = load_task(cfg, task.task_id)
    ref = routes.reference_for_generation(cfg, task.task_id, stored.ready_generation)
    assert ref is not None
    route = routes.route_key(ref.queue_scope, cfg.machine_name)
    catalog = store.read_json(routes.catalog_path(cfg.shared_root, route, ref.catalog_page))["ready_catalog"]
    partition = store.read_json(
        routes.partition_record_path(cfg.shared_root, ref.queue_scope, cfg.machine_name, ref.partition)
    )["ready_partition"]
    ready_status = read_ready_index_status(cfg)

    res = reserve(
        runtime.project_paths(binding.project_id)["root"],
        task.task_id,
        [0],
        project_id=binding.project_id,
        shared_root=str(cfg.shared_root),
        machine_name=cfg.machine_name,
        attempt_id=f"{task.task_id}-attempt-1",
        fencing_token=1,
        executor_epoch="a" * 32,
        executor_request_id="b" * 32,
        registration_generation=binding.registration_generation,
    )
    offer = {
        "project_id": binding.project_id,
        "shared_root": str(cfg.shared_root),
        "registration_generation": binding.registration_generation,
        "task_id": task.task_id,
        "lane": "gpu",
        "attempt_id": f"{task.task_id}-attempt-1",
        "attempt_number": 1,
        "fencing_token": 1,
        "group_name": None,
        "admitted_as_borrow": False,
        "group_dispatch_epoch": None,
        "group_worker_set_epoch": None,
        "worker_state_epoch": None,
        "worker_scheduling_role": None,
        "gpu_limit_gpus": None,
        "reservation_id": res["reservation"]["reservation_id"],
        "gpu_ids": list(res["reservation"]["gpu_ids"]),
        "cpu_slots": 0,
    }
    candidate = {
        "task_id": task.task_id,
        "group_name": None,
        "task_revision": stored.meta["revision"],
        "ready_generation": stored.ready_generation,
        "ready_scope": ref.queue_scope,
        "home_machine": ref.home_machine,
        "partition": ref.partition,
        "catalog_page": ref.catalog_page,
        "marker_name": ref.marker_name,
        "ready_identity": ref.identity,
        "catalog_revision": catalog["revision"],
        "ready_revision": partition["revision"],
        "attempt_number": 1,
        "attempt_id": f"{task.task_id}-attempt-1",
        "fencing_token": 1,
        "lane": "gpu",
        "requested_gpus": 1,
        "requested_cpus": 0,
        "admission_role": "primary",
    }
    source_revisions = {
        "ready_index": ready_status["revision"],
        "task": stored.meta["revision"],
        "ready_catalog": catalog["revision"],
        "ready_partition": partition["revision"],
    }
    req = SimpleNamespace(
        request_id=uuid.uuid4().hex,
        operation_kind="scheduler_claim",
        project_id=binding.project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=binding.registration_generation,
        registry_revision=revision,
        runtime_id=binding.runtime_instance_id,
        executor_epoch="a" * 32,
        parameters={
            "machine_name": cfg.machine_name,
            "candidate": candidate,
            "offer": offer,
            "admission_role": "primary",
        },
        source_revisions=source_revisions,
    )
    paths = runtime.paths
    _write_active_epoch(paths, binding.runtime_instance_id)
    fence = fence_module.MutationFence(req, runtime.root, paths)

    auth_lock_entries = 0
    real_auth_locks = project_io_transitions.authority_locks

    def spy_auth_locks(*args, **kwargs):
        nonlocal auth_lock_entries
        auth_lock_entries += 1
        return real_auth_locks(*args, **kwargs)

    reg_reads = 0
    reg_path = machine_registration_path(cfg.shared_root, cfg.machine_name)
    real_load_reg = fence_module.load_machine_registration
    real_trans_load_reg = project_io_transitions.load_machine_registration

    def spy_fence_load_reg(c):
        nonlocal reg_reads
        if machine_registration_path(c.shared_root, c.machine_name) == reg_path:
            reg_reads += 1
        return real_load_reg(c)

    def spy_trans_load_reg(c):
        nonlocal reg_reads
        if machine_registration_path(c.shared_root, c.machine_name) == reg_path:
            reg_reads += 1
        return real_trans_load_reg(c)

    with monkeypatch.context() as patch:
        patch.setattr(project_io_transitions, "authority_locks", spy_auth_locks)
        patch.setattr(fence_module, "load_machine_registration", spy_fence_load_reg)
        patch.setattr(project_io_transitions, "load_machine_registration", spy_trans_load_reg)
        result = scheduler_ops._scheduler_claim(req, runtime.root, fence)

    assert result["outcome"] == "claimed"
    assert auth_lock_entries == 1
    assert reg_reads <= 2

    # Concurrent duplicate claim committing during unlocked pre-lock checks must still return claimed
    # when either log_admission_status != "ready" or claim_binding_is_current == False.
    from qqtools.plugins.qexp.runtime import attempt_logs as attempt_logs_module
    from qqtools.plugins.qexp.runtime import tasks as tasks_module

    stale_revisions = {**source_revisions, "task": stored.meta["revision"] - 1}
    dup_req = SimpleNamespace(
        request_id=uuid.uuid4().hex,
        operation_kind="scheduler_claim",
        project_id=binding.project_id,
        canonical_shared_root=str(binding.shared_root),
        registration_generation=binding.registration_generation,
        registry_revision=revision,
        runtime_id=binding.runtime_instance_id,
        executor_epoch="a" * 32,
        parameters={
            "machine_name": cfg.machine_name,
            "candidate": candidate,
            "offer": offer,
            "admission_role": "primary",
        },
        source_revisions=stale_revisions,
    )
    real_load_task = tasks_module.load_task
    real_committed_evidence = scheduler_ops._committed_claim_evidence

    for trigger in ("attempt_logs_unverified", "candidate_stale"):
        dup_fence = fence_module.MutationFence(dup_req, runtime.root, paths)
        load_calls = 0
        evidence_calls = 0

        def pre_claim_then_committed(c, tid):
            nonlocal load_calls
            load_calls += 1
            if load_calls == 1 and tid == task.task_id:
                return stored
            return real_load_task(c, tid)

        def spy_committed_evidence(c, cand, off):
            nonlocal evidence_calls
            evidence_calls += 1
            return real_committed_evidence(c, cand, off)

        with monkeypatch.context() as patch:
            patch.setattr(tasks_module, "load_task", pre_claim_then_committed)
            patch.setattr(scheduler_ops, "_committed_claim_evidence", spy_committed_evidence)
            if trigger == "attempt_logs_unverified":
                patch.setattr(attempt_logs_module, "log_admission_status", lambda *_a, **_kw: {"state": "blocked"})
            else:
                patch.setattr(scheduler_ops, "claim_binding_is_current", lambda *_a, **_kw: False)
            dup_out = scheduler_ops._scheduler_claim(dup_req, runtime.root, dup_fence)
        assert dup_out["outcome"] == "claimed"
        assert evidence_calls == 1

    # Also test pre-lock no_claim fallback inside claim_project_io_candidate directly when checked_under_lock=False.
    direct_out = project_io_transitions.claim_project_io_candidate(
        cfg,
        candidate,
        offer,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
        admission_role="primary",
        source_revisions=stale_revisions,
        mutation_fence=lambda: None,
        initial_task=stored,
        checked_under_lock=False,
    )
    assert direct_out["outcome"] == "claimed"

    # Verify save_task receives mutation_fence=mutation_fence inside claim_project_io_candidate.
    task2 = submit(cfg, ["echo", "fenced-claim"])
    stored2 = load_task(cfg, task2.task_id)
    ref2 = routes.reference_for_generation(cfg, task2.task_id, stored2.ready_generation)
    assert ref2 is not None
    route2 = routes.route_key(ref2.queue_scope, cfg.machine_name)
    cat2 = store.read_json(routes.catalog_path(cfg.shared_root, route2, ref2.catalog_page))["ready_catalog"]
    part2 = store.read_json(
        routes.partition_record_path(cfg.shared_root, ref2.queue_scope, cfg.machine_name, ref2.partition)
    )["ready_partition"]
    rs2 = read_ready_index_status(cfg)
    res2 = reserve(
        runtime.project_paths(binding.project_id)["root"],
        task2.task_id,
        [1],
        project_id=binding.project_id,
        shared_root=str(cfg.shared_root),
        machine_name=cfg.machine_name,
        attempt_id=f"{task2.task_id}-attempt-1",
        fencing_token=1,
        executor_epoch="a" * 32,
        executor_request_id="c" * 32,
        registration_generation=binding.registration_generation,
    )
    # Use a distinct GPU slot if 0 is already reserved, or release res first.
    seen_mutation_fence: list[object] = []
    real_save_task = project_io_transitions.save_task

    def spy_save_task(c, t, *, mutation_fence=None):
        seen_mutation_fence.append(mutation_fence)
        if len(seen_mutation_fence) == 1:
            raise fence_module.BindingAuthorityChanged
        return real_save_task(c, t, mutation_fence=mutation_fence)

    offer2 = {
        **offer,
        "task_id": task2.task_id,
        "attempt_id": f"{task2.task_id}-attempt-1",
        "reservation_id": res2["reservation"]["reservation_id"],
        "gpu_ids": list(res2["reservation"]["gpu_ids"]),
    }
    cand2 = {
        **candidate,
        "task_id": task2.task_id,
        "task_revision": stored2.meta["revision"],
        "ready_generation": stored2.ready_generation,
        "partition": ref2.partition,
        "catalog_page": ref2.catalog_page,
        "marker_name": ref2.marker_name,
        "ready_identity": ref2.identity,
        "catalog_revision": cat2["revision"],
        "ready_revision": part2["revision"],
        "attempt_id": f"{task2.task_id}-attempt-1",
    }
    sr2 = {
        "ready_index": rs2["revision"],
        "task": stored2.meta["revision"],
        "ready_catalog": cat2["revision"],
        "ready_partition": part2["revision"],
    }
    req2 = SimpleNamespace(
        request_id=uuid.uuid4().hex,
        operation_kind="scheduler_claim",
        project_id=binding.project_id,
        canonical_shared_root=str(cfg.shared_root),
        registration_generation=binding.registration_generation,
        registry_revision=revision,
        runtime_id=binding.runtime_instance_id,
        executor_epoch="a" * 32,
        parameters={
            "machine_name": cfg.machine_name,
            "candidate": cand2,
            "offer": offer2,
            "admission_role": "primary",
        },
        source_revisions=sr2,
    )
    fence2 = fence_module.MutationFence(req2, runtime.root, paths)
    with monkeypatch.context() as patch:
        patch.setattr(project_io_transitions, "save_task", spy_save_task)
        with pytest.raises(fence_module.BindingAuthorityChanged):
            scheduler_ops._scheduler_claim(req2, runtime.root, fence2)
    assert seen_mutation_fence == [fence2.require_current]


def test_mutation_fence_registration_caching_and_invalidation_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, cfg, binding, revision = _setup_registered_project(tmp_path)
    _write_active_epoch(runtime.paths, binding.runtime_instance_id)

    # MutationFence must never invoke clock_capability(cfg).
    monkeypatch.setattr(
        lease,
        "clock_capability",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("MutationFence must not call clock_capability")),
    )

    reg_reads = 0
    real_load_reg = fence_module.load_machine_registration

    def spy_load_reg(c):
        nonlocal reg_reads
        reg_reads += 1
        return real_load_reg(c)

    monkeypatch.setattr(fence_module, "load_machine_registration", spy_load_reg)

    req = _make_request(binding, revision, operation_kind="upgrade_service")
    fence = fence_module.MutationFence(req, runtime.root, runtime.paths)
    fence.binding_checker = lambda: fence_module.claim_binding_is_current(req, runtime.root, cfg)

    # 1. Healthy clock & valid bounded lease within <= 0.5s: caches after first before_write.
    with fence.scope(cfg.shared_root):
        for _ in range(5):
            fence.before_write()
    assert reg_reads == 1

    # 2. Monotonic ceiling > 0.5s forces reg re-read but reuses cached lease policy on the same MutationFence.
    now_mono = time.monotonic()
    mono_value = [now_mono]
    monkeypatch.setattr(fence_module.time, "monotonic", lambda: mono_value[0])
    policy_reads = 0
    real_load_lease_policy = fence_module.load_lease_policy

    def spy_load_lease_policy(c):
        nonlocal policy_reads
        policy_reads += 1
        return real_load_lease_policy(c)

    monkeypatch.setattr(fence_module, "load_lease_policy", spy_load_lease_policy)
    reg_reads = 0
    fence2 = fence_module.MutationFence(req, runtime.root, runtime.paths)
    fence2.binding_checker = lambda: fence_module.claim_binding_is_current(req, runtime.root, cfg)
    with fence2.scope(cfg.shared_root):
        fence2.before_write()
        assert reg_reads == 1
        assert policy_reads == 1
        fence2.before_write()
        assert reg_reads == 1
        mono_value[0] = now_mono + 0.6
        # Keep clock_health fresh against shifted monotonic clock.
        _make_healthy_clock_health(runtime.root, binding.project_id)
        fence2.before_write()
        assert reg_reads == 2
        assert policy_reads == 1
    monkeypatch.undo()
    monkeypatch.setattr(fence_module, "load_machine_registration", spy_load_reg)

    # 3. Same-machine registration_transaction disables caching.
    reg_reads = 0
    tx_path = runtime.paths["registration_transaction"]
    tx_path.write_text("{}", encoding="utf-8")
    with fence.scope(cfg.shared_root):
        fence.before_write()
        fence.before_write()
    assert reg_reads == 2
    tx_path.unlink()

    # 4. Unconfirmed project-recovery record disables caching.
    reg_reads = 0
    digest = hashlib.sha256(json.dumps(binding.project_id, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    rec_path = runtime.root / "project-recovery" / f"current-{digest}.json"
    rec_path.parent.mkdir(parents=True, exist_ok=True)
    rec_path.write_text(json.dumps({"project_recovery": {"phase": "prepared"}}), encoding="utf-8")
    with fence.scope(cfg.shared_root):
        fence.before_write()
        fence.before_write()
    assert reg_reads == 2
    rec_path.unlink()

    # 5. Missing/unhealthy clock_health (holder_bound mode) disables caching and fails fast before loading lease policy.
    reg_reads = 0
    clock_policy_reads = 0
    real_load_lease_policy_5 = fence_module.load_lease_policy

    def spy_load_lease_policy_5(c):
        nonlocal clock_policy_reads
        clock_policy_reads += 1
        return real_load_lease_policy_5(c)

    clock_path = local_paths(machine_project_paths(runtime.root, binding.project_id)["root"])["clock_health"]
    clock_path.unlink()
    no_clock_fence = fence_module.MutationFence(req, runtime.root, runtime.paths)
    no_clock_fence.binding_checker = lambda: fence_module.claim_binding_is_current(req, runtime.root, cfg)
    with monkeypatch.context() as patch:
        patch.setattr(fence_module, "load_lease_policy", spy_load_lease_policy_5)
        with no_clock_fence.scope(cfg.shared_root):
            no_clock_fence.before_write()
            no_clock_fence.before_write()
    assert reg_reads == 2
    assert clock_policy_reads == 0
    _make_healthy_clock_health(runtime.root, binding.project_id)

    # 6. Near-expiry registration (now_utc + write_budget >= safe_deadline_utc) disables caching.
    reg_reads = 0
    env = load_machine_registration(cfg)
    assert env is not None
    near_expiry = (
        (datetime.now(timezone.utc) + timedelta(seconds=3)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    env["registration"]["eligibility_expires_at"] = near_expiry
    save_machine_registration(cfg, env)
    with fence.scope(cfg.shared_root):
        fence.before_write()
        fence.before_write()
    assert reg_reads == 2

    # 7. Expired registration & require_eligible=False (registration_renew) never cache.
    reg_reads = 0
    expired = (
        (datetime.now(timezone.utc) - timedelta(seconds=60)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    env["registration"]["eligibility_expires_at"] = expired
    save_machine_registration(cfg, env)
    renew_fence = fence_module.MutationFence(req, runtime.root, runtime.paths)
    with machine_ops.request_registration_guard(
        req,
        runtime.root,
        cfg,
        renew_fence,
        allow_reactivation=True,
    ):
        reg_reads = 0
        renew_fence.before_write()
        renew_fence.before_write()
    assert reg_reads == 2

    # 8. Mismatched request/runtime_root or registration runtime fields never hit or populate cache.
    valid_expiry = (
        (datetime.now(timezone.utc) + timedelta(minutes=30)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    env["registration"]["eligibility_expires_at"] = valid_expiry
    save_machine_registration(cfg, env)
    reg_reads = 0
    with fence.scope(cfg.shared_root):
        fence.before_write()
        assert reg_reads == 1
        # Calling claim_binding_is_current with a different request identity must bypass fence cache.
        from dataclasses import replace as dc_replace

        other_req = dc_replace(req, registration_generation="other-generation")
        assert fence_module.claim_binding_is_current(other_req, runtime.root, cfg) is False
        # try_cache_registration rejects registration whose runtime_instance_id or runtime_root mismatches.
        bad_reg = dict(env["registration"], runtime_instance_id="wrong-runtime-id")
        fence.try_cache_registration(cfg, bad_reg, require_eligible=True)
        assert fence.has_valid_cached_registration(require_eligible=True) is False
        bad_root_reg = dict(env["registration"], runtime_root="/tmp/other-runtime-root")
        fence.try_cache_registration(cfg, bad_root_reg, require_eligible=True)
        assert fence.has_valid_cached_registration(require_eligible=True) is False
