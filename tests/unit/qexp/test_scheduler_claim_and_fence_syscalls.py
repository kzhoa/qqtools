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
    real_load_task = project_io_transitions.load_task
    real_inspect_claim = project_io_transitions.inspect_committed_claim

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

        def spy_inspect_claim(c, cand, off):
            nonlocal evidence_calls
            evidence_calls += 1
            return real_inspect_claim(c, cand, off)

        with monkeypatch.context() as patch:
            patch.setattr(project_io_transitions, "load_task", pre_claim_then_committed)
            patch.setattr(project_io_transitions, "inspect_committed_claim", spy_inspect_claim)
            if trigger == "attempt_logs_unverified":
                patch.setattr(project_io_transitions, "log_admission_status", lambda *_a, **_kw: {"state": "blocked"})
            else:
                patch.setattr(scheduler_ops, "claim_binding_is_current", lambda *_a, **_kw: False)
            dup_out = scheduler_ops._scheduler_claim(dup_req, runtime.root, dup_fence)
        assert dup_out["outcome"] == "claimed"
        assert evidence_calls == 1

    # Also test pre-lock no_claim fallback inside claim_project_io_candidate directly.
    direct_out = project_io_transitions.claim_project_io_candidate(
        cfg,
        candidate,
        offer,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
        admission_role="primary",
        source_revisions=stale_revisions,
        mutation_fence=lambda: None,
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


def test_claim_replay_capability_split_and_partial_commit_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    from qqtools.plugins.qexp.runtime.paths import attempt_path

    # 1. Explicit dual-entry contract: read-only inspect takes only (cfg, candidate, offer),
    #    claim_project_io_candidate drops initial_task/checked_under_lock, and MutationFence
    #    implements RegistrationCacheCapability without __self__ reflection.
    inspect_params = tuple(inspect.signature(project_io_transitions.inspect_committed_claim).parameters)
    assert inspect_params == ("cfg", "candidate", "offer")
    claim_params = inspect.signature(project_io_transitions.claim_project_io_candidate).parameters
    assert "initial_task" not in claim_params
    assert "checked_under_lock" not in claim_params
    assert "registration_cache" in claim_params
    assert issubclass(fence_module.MutationFence, project_io_transitions.RegistrationCacheCapability)

    runtime, cfg, binding, revision = _setup_registered_project(tmp_path)
    _write_active_epoch(runtime.paths, binding.runtime_instance_id, epoch="b" * 32)
    task = submit(cfg, ["echo", "capability-split"])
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
        executor_request_id="d" * 32,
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
        "lane": "gpu",
        "requested_gpus": 1,
        "requested_cpus": 0,
        "task_revision": stored.meta["revision"],
        "ready_generation": stored.ready_generation,
        "queue_rank": stored.queue_rank,
        "bucket_key": bucket_address_for_task(stored).bucket_key,
        "admission_role": "primary",
        "attempt_number": 1,
        "fencing_token": 1,
        "attempt_id": f"{task.task_id}-attempt-1",
    }
    old_epoch_req = SimpleNamespace(
        request_id="e" * 32,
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
        source_revisions={"task": stored.meta["revision"]},
    )
    current_epoch = fence_module.read_epoch(runtime.paths)
    process = SimpleNamespace(
        request_id="e" * 32,
        operation_kind="scheduler_claim",
        runtime_id=binding.runtime_instance_id,
        executor_epoch="a" * 32,
        pid=12345,
        start_time_ticks=1,
        started_at=utc_now(),
    )

    # 2. Old-epoch fenced reconciliation is strictly read-only when no claim exists:
    #    must never invoke claim_project_io_candidate, save_task, or persist_clock_observation.
    published: list[tuple[str, str | None, dict[str, object]]] = []

    def capture_publish(_rt, _paths, _req, _proc, status, reason_code, evidence, **_kwargs) -> bool:
        published.append((status, reason_code, dict(evidence)))
        return True

    def forbid(*_args, **_kwargs):
        raise AssertionError("fenced reconciliation must never write or mutate shared truth")

    with monkeypatch.context() as patch:
        patch.setattr(project_io_transitions, "claim_project_io_candidate", forbid)
        patch.setattr(project_io_transitions, "save_task", forbid)
        patch.setattr(project_io_transitions, "persist_clock_observation", forbid)
        rc = scheduler_ops.reconcile_fenced_claim(
            old_epoch_req,  # type: ignore[arg-type]
            runtime.root,
            runtime.paths,
            process,
            current_epoch,
            publish_result=capture_publish,
        )
    assert rc == 0
    assert published == [("fenced", "project_io_executor_epoch_fenced", {})]
    assert not attempt_path(cfg.shared_root, task.task_id, 1).exists()

    # 3. No __self__ reflection: a bound method on an object with cache hooks is NOT touched
    #    unless explicitly passed via registration_cache.
    class _ReflectedTrap:
        def fence(self) -> None:
            return None

        def try_cache_registration(self, *_a, **_kw) -> None:
            raise AssertionError("claim_project_io_candidate must not reflect on mutation_fence.__self__")

        def invalidate_registration_cache(self) -> None:
            raise AssertionError("claim_project_io_candidate must not reflect on mutation_fence.__self__")

    trap = _ReflectedTrap()
    claimed = project_io_transitions.claim_project_io_candidate(
        cfg,
        candidate,
        offer,
        project_id=binding.project_id,
        registration_generation=binding.registration_generation,
        admission_role="primary",
        source_revisions={"task": stored.meta["revision"]},
        mutation_fence=trap.fence,
    )
    assert claimed["outcome"] == "claimed"

    # 4. Task-only partial commit (missing Attempt): never degrades to no_claim or fenced;
    #    raises into outcome_unknown so live reservations are never released.
    attempt_file = attempt_path(cfg.shared_root, task.task_id, 1)
    assert attempt_file.exists()
    saved_attempt_text = attempt_file.read_text(encoding="utf-8")
    attempt_file.unlink()

    with pytest.raises(RuntimeError, match="not yet durably materialized"):
        project_io_transitions.inspect_committed_claim(cfg, candidate, offer)

    with pytest.raises(RuntimeError, match="not yet durably materialized"):
        project_io_transitions.claim_project_io_candidate(
            cfg,
            candidate,
            offer,
            project_id=binding.project_id,
            registration_generation=binding.registration_generation,
            admission_role="primary",
            source_revisions={"task": stored.meta["revision"]},
            mutation_fence=lambda: None,
            binding_is_current=lambda: False,
        )

    published.clear()
    rc_unknown = scheduler_ops.reconcile_fenced_claim(
        old_epoch_req,  # type: ignore[arg-type]
        runtime.root,
        runtime.paths,
        process,
        current_epoch,
        publish_result=capture_publish,
    )
    assert rc_unknown == 0
    assert published == [("outcome_unknown", "project_io_outcome_unknown", {})]

    # 5. Malformed matching Attempt JSON, missing "attempt" key, or structurally incomplete
    #    identity-only Attempt document must raise RuntimeError (never replay as claimed and
    #    never collapse into no_claim or fenced) during both journal and binding rejections.
    import json

    from qqtools.plugins.qexp.runtime.paths import task_path

    identity_only_attempt = json.dumps(
        {
            "attempt": {
                "machine_name": cfg.machine_name,
                "attempt_id": candidate["attempt_id"],
                "task_id": candidate["task_id"],
                "attempt_number": candidate["attempt_number"],
                "reservation_id": offer["reservation_id"],
                "current_fencing_token": candidate["fencing_token"],
                "assigned_gpus": list(offer["gpu_ids"]),
                "phase": "claimed",
            }
        }
    )
    valid_attempt_doc = json.loads(saved_attempt_text)
    null_lease_attempt = json.dumps({**valid_attempt_doc, "attempt": {**valid_attempt_doc["attempt"], "lease": None}})
    bool_gpu_attempt = json.dumps(
        {**valid_attempt_doc, "attempt": {**valid_attempt_doc["attempt"], "assigned_gpus": [False]}}
    )
    bool_token_attempt = json.dumps(
        {**valid_attempt_doc, "attempt": {**valid_attempt_doc["attempt"], "current_fencing_token": True}}
    )
    bool_num_attempt = json.dumps(
        {**valid_attempt_doc, "attempt": {**valid_attempt_doc["attempt"], "attempt_number": True}}
    )
    pairs_attempt = json.dumps({"attempt": list(valid_attempt_doc["attempt"].items())})
    real_load_task = project_io_transitions.load_task
    for payload in (
        "{not valid json",
        "{}",
        identity_only_attempt,
        null_lease_attempt,
        bool_gpu_attempt,
        bool_token_attempt,
        bool_num_attempt,
        pairs_attempt,
    ):
        attempt_file.write_text(payload, encoding="utf-8")
        with pytest.raises(RuntimeError, match="invalid attempt evidence"):
            project_io_transitions.inspect_committed_claim(cfg, candidate, offer)
        for trigger in ("attempt_logs_unverified", "candidate_stale"):
            load_calls = 0

            def stale_initial_then_real(c, tid):
                nonlocal load_calls
                load_calls += 1
                if load_calls == 1 and tid == task.task_id:
                    return stored
                return real_load_task(c, tid)

            with monkeypatch.context() as patch:
                patch.setattr(project_io_transitions, "load_task", stale_initial_then_real)
                if trigger == "attempt_logs_unverified":
                    patch.setattr(
                        project_io_transitions,
                        "log_admission_status",
                        lambda *_a, **_kw: {"state": "blocked"},
                    )
                    binding_check = None
                else:
                    binding_check = lambda: False
                with pytest.raises(RuntimeError, match="invalid attempt evidence"):
                    project_io_transitions.claim_project_io_candidate(
                        cfg,
                        candidate,
                        offer,
                        project_id=binding.project_id,
                        registration_generation=binding.registration_generation,
                        admission_role="primary",
                        source_revisions={"task": stored.meta["revision"]},
                        mutation_fence=lambda: None,
                        binding_is_current=binding_check,
                    )
        published.clear()
        rc_malformed = scheduler_ops.reconcile_fenced_claim(
            old_epoch_req,  # type: ignore[arg-type]
            runtime.root,
            runtime.paths,
            process,
            current_epoch,
            publish_result=capture_publish,
        )
        assert rc_malformed == 0
        assert published == [("outcome_unknown", "project_io_outcome_unknown", {})]

    # 6. Contradictory Task ownership (matching active_claim with missing/inconsistent
    #    current_attempt_number or current_attempt_id) must raise into outcome_unknown
    #    instead of returning None / no_claim / fenced.
    task_file = task_path(cfg.shared_root, task.task_id)
    saved_task_text = task_file.read_text(encoding="utf-8")
    try:
        contradictory_doc = json.loads(saved_task_text)
        contradictory_doc["task"]["attempt_control"]["current_attempt_number"] = None
        task_file.write_text(json.dumps(contradictory_doc), encoding="utf-8")

        with pytest.raises(RuntimeError, match="inconsistent task attempt control"):
            project_io_transitions.inspect_committed_claim(cfg, candidate, offer)
        for trigger in ("attempt_logs_unverified", "candidate_stale"):
            with monkeypatch.context() as patch:
                if trigger == "attempt_logs_unverified":
                    patch.setattr(
                        project_io_transitions,
                        "log_admission_status",
                        lambda *_a, **_kw: {"state": "blocked"},
                    )
                    binding_check = None
                else:
                    binding_check = lambda: False
                with pytest.raises(RuntimeError, match="inconsistent task attempt control"):
                    project_io_transitions.claim_project_io_candidate(
                        cfg,
                        candidate,
                        offer,
                        project_id=binding.project_id,
                        registration_generation=binding.registration_generation,
                        admission_role="primary",
                        source_revisions={"task": stored.meta["revision"]},
                        mutation_fence=lambda: None,
                        binding_is_current=binding_check,
                    )
        published.clear()
        rc_contradictory = scheduler_ops.reconcile_fenced_claim(
            old_epoch_req,  # type: ignore[arg-type]
            runtime.root,
            runtime.paths,
            process,
            current_epoch,
            publish_result=capture_publish,
        )
        assert rc_contradictory == 0
        assert published == [("outcome_unknown", "project_io_outcome_unknown", {})]

        # Also verify incomplete active_claim identity (e.g., missing attempt_number) raises
        # into outcome_unknown instead of returning None / no_claim / fenced.
        attempt_file.write_text(saved_attempt_text, encoding="utf-8")
        incomplete_claim_doc = json.loads(saved_task_text)
        incomplete_claim_doc["task"]["claim_control"]["active_claim"].pop("attempt_number", None)
        task_file.write_text(json.dumps(incomplete_claim_doc), encoding="utf-8")

        with pytest.raises(RuntimeError, match="incomplete identity evidence"):
            project_io_transitions.inspect_committed_claim(cfg, candidate, offer)
        for trigger in ("attempt_logs_unverified", "candidate_stale"):
            with monkeypatch.context() as patch:
                if trigger == "attempt_logs_unverified":
                    patch.setattr(
                        project_io_transitions,
                        "log_admission_status",
                        lambda *_a, **_kw: {"state": "blocked"},
                    )
                    binding_check = None
                else:
                    binding_check = lambda: False
                with pytest.raises(RuntimeError, match="incomplete identity evidence"):
                    project_io_transitions.claim_project_io_candidate(
                        cfg,
                        candidate,
                        offer,
                        project_id=binding.project_id,
                        registration_generation=binding.registration_generation,
                        admission_role="primary",
                        source_revisions={"task": stored.meta["revision"]},
                        mutation_fence=lambda: None,
                        binding_is_current=binding_check,
                    )
        published.clear()
        rc_incomplete_claim = scheduler_ops.reconcile_fenced_claim(
            old_epoch_req,  # type: ignore[arg-type]
            runtime.root,
            runtime.paths,
            process,
            current_epoch,
            publish_result=capture_publish,
        )
        assert rc_incomplete_claim == 0
        assert published == [("outcome_unknown", "project_io_outcome_unknown", {})]

        # 7. Missing or corrupt Task file on initial load or during rejection-time replay
        #    must propagate into outcome_unknown (never return no_claim).
        task_file.write_text("{corrupt task json", encoding="utf-8")
        for trigger in ("attempt_logs_unverified", "candidate_stale"):
            with monkeypatch.context() as patch:
                if trigger == "attempt_logs_unverified":
                    patch.setattr(
                        project_io_transitions,
                        "log_admission_status",
                        lambda *_a, **_kw: {"state": "blocked"},
                    )
                    binding_check = None
                else:
                    binding_check = lambda: False
                with pytest.raises(ValueError):
                    project_io_transitions.claim_project_io_candidate(
                        cfg,
                        candidate,
                        offer,
                        project_id=binding.project_id,
                        registration_generation=binding.registration_generation,
                        admission_role="primary",
                        source_revisions={"task": stored.meta["revision"]},
                        mutation_fence=lambda: None,
                        binding_is_current=binding_check,
                    )

        task_file.unlink()
        for trigger in ("attempt_logs_unverified", "candidate_stale"):
            with monkeypatch.context() as patch:
                if trigger == "attempt_logs_unverified":
                    patch.setattr(
                        project_io_transitions,
                        "log_admission_status",
                        lambda *_a, **_kw: {"state": "blocked"},
                    )
                    binding_check = None
                else:
                    binding_check = lambda: False
                with pytest.raises(FileNotFoundError):
                    project_io_transitions.claim_project_io_candidate(
                        cfg,
                        candidate,
                        offer,
                        project_id=binding.project_id,
                        registration_generation=binding.registration_generation,
                        admission_role="primary",
                        source_revisions={"task": stored.meta["revision"]},
                        mutation_fence=lambda: None,
                        binding_is_current=binding_check,
                    )

            # Task readable initially, then missing during rejection-time replay.
            load_calls = 0

            def initial_ok_then_missing(c, tid):
                nonlocal load_calls
                load_calls += 1
                if load_calls == 1 and tid == task.task_id:
                    return stored
                return real_load_task(c, tid)

            with monkeypatch.context() as patch:
                patch.setattr(project_io_transitions, "load_task", initial_ok_then_missing)
                if trigger == "attempt_logs_unverified":
                    patch.setattr(
                        project_io_transitions,
                        "log_admission_status",
                        lambda *_a, **_kw: {"state": "blocked"},
                    )
                    binding_check = None
                else:
                    binding_check = lambda: False
                with pytest.raises(FileNotFoundError):
                    project_io_transitions.claim_project_io_candidate(
                        cfg,
                        candidate,
                        offer,
                        project_id=binding.project_id,
                        registration_generation=binding.registration_generation,
                        admission_role="primary",
                        source_revisions={"task": stored.meta["revision"]},
                        mutation_fence=lambda: None,
                        binding_is_current=binding_check,
                    )
    finally:
        task_file.write_text(saved_task_text, encoding="utf-8")
