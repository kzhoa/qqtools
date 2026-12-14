"""Unit and syscall-count tests for scheduler claim and mutation fence registration caching."""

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
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.infrastructure.clock import ClockObservation
from qqtools.plugins.qexp.layout import load_machine_registration, save_machine_registration
from qqtools.plugins.qexp.runtime import lease, store
from qqtools.plugins.qexp.runtime.paths import local_paths, machine_project_paths, machine_registration_path
from qqtools.plugins.qexp.runtime.ready_v3 import bucket_address_for_task
from qqtools.plugins.qexp.runtime.records import utc_now
from qqtools.plugins.qexp.runtime.resources.reservations import reserve
from qqtools.plugins.qexp.runtime.tasks import load_task
from qqtools.plugins.qexp.scheduling import project_io_transitions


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


def test_scheduler_claim_single_lock_and_pre_lock_duplicate_race_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime, cfg, binding, revision = _setup_registered_project(tmp_path)
    task = submit(cfg, ["echo", "claim"])
    stored = load_task(cfg, task.task_id)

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
        "scheduling_model": "ranked_queue_v1",
        "kind": "ready_v3_bucket_entry",
        "task_id": task.task_id,
        "group_name": None,
        "task_revision": stored.meta["revision"],
        "ready_generation": stored.ready_generation,
        "queue_rank": stored.queue_rank,
        "bucket_key": bucket_address_for_task(stored).bucket_key,
        "attempt_number": 1,
        "attempt_id": f"{task.task_id}-attempt-1",
        "fencing_token": 1,
        "lane": "gpu",
        "requested_gpus": 1,
        "requested_cpus": 0,
        "admission_role": "primary",
    }
    source_revisions = {
        "task": stored.meta["revision"],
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

    assert result["outcome"] == "claimed", result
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
        "queue_rank": stored2.queue_rank,
        "bucket_key": bucket_address_for_task(stored2).bucket_key,
        "attempt_id": f"{task2.task_id}-attempt-1",
    }
    sr2 = {
        "task": stored2.meta["revision"],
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
