"""Regression tests for Round-5 Audit Fix Track R5-C2 (T1-F2, T1-F3, T1-F4, T1-F9)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest, RenewLeaseRequest
from qqtools.plugins.qexp.project.gather import GatherSlotSnapshot, GatherTargetRef
from qqtools.plugins.qexp.project.lease import read_task_lease
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationRenewRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import PlacementMode, SubmissionItemInput, SubmissionRequest, TaskPlacement

_RT_A = "a" * 64
_GEN_A = "0123456789abcdef0123456789abcdef"
_HOST_A = "host-a"
_BOOT_SAME = "11111111-1111-4111-8111-111111111111"


def _setup_store(
    tmp_path: Path,
    *,
    machine_name: str = "gpu-a",
    now_fn=None,
) -> tuple[ProjectStore, kernel.VerifiedActor, kernel.VerifiedActor]:
    shared = tmp_path / "shared"
    dstore = storage.DurableStore()
    proj = ProjectStore(
        shared,
        storage=dstore,
        now_fn=now_fn or (lambda: datetime.now(timezone.utc)),
        require_class_a_for_multiwriter=False,
    )
    mach = kernel.MachineName(machine_name)
    rt = kernel.RuntimeId(_RT_A)
    gen = kernel.Incarnation(_GEN_A)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=mach)
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=mach,
        runtime_id=rt,
        executor_epoch=kernel.Epoch(1),
        registration_generation=gen,
    )
    proj.initialize_project(actor=cli_actor, project_id=kernel.ProjectId("proj-r5-c2"))
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=mach,
            runtime_id=rt,
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId(_HOST_A),
            registration_generation=gen,
            lease_ttl_seconds=3600.0,
        ),
        actor=cli_actor,
    )
    return proj, cli_actor, agent_actor


def _make_obs(
    obs_id: str,
    observed_at: datetime,
    *,
    mono: float = 100.0,
    boot_id: str = _BOOT_SAME,
    err: float = 0.010,
    drift: float = 0.0001,
) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=observed_at,
        monotonic_observed_at=mono,
        boot_id=kernel.BootId(boot_id),
        lower_error_seconds=-err,
        upper_error_seconds=err,
        max_drift_rate=drift,
        provider_margin_seconds=0.0,
    )


def _submit_task(
    proj: ProjectStore,
    cli_actor: kernel.VerifiedActor,
    *,
    tx_id: str,
    lane: kernel.Lane = kernel.Lane.GPU,
    requested_gpus: int | None = 1,
    requested_cpus: int | None = None,
    depends_on: tuple[kernel.TaskId, ...] = (),
) -> kernel.TaskId:
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=(kernel.MachineName("gpu-a"),))
    prepared = proj.prepare_submission(
        SubmissionRequest(
            idempotency_key=tx_id,
            items=(
                SubmissionItemInput(
                    command=("true",),
                    working_directory="/tmp",
                    lane=lane,
                    requested_gpus=requested_gpus,
                    requested_cpus=requested_cpus,
                    placement=placement,
                    depends_on_task_ids=depends_on,
                ),
            ),
        ),
        actor=cli_actor,
    )
    out = proj.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli_actor,
    )
    assert out.status == "committed"
    return out.task_ids[0]


# ---------------------------------------------------------------------------
# T1-F2: IDLE Gather slot must still serialize GPU claims with GATHER(60)
# ---------------------------------------------------------------------------


def test_t1_f2_gpu_claim_acquires_exclusive_gather_lock_when_slot_idle(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    task_id = _submit_task(proj, cli_actor, tx_id="tx-sub-f2-sh")

    claims_svc = proj._services().execution_claim_service
    recorded_specs: list[list[tuple[int, str, str]]] = []
    orig_acquire = claims_svc._locks.acquire_specs

    def spy_acquire(specs):
        recorded_specs.append([(s.key.rank, s.key.path.name, s.mode) for s in specs])
        return orig_acquire(specs)

    claims_svc._locks.acquire_specs = spy_acquire  # type: ignore[method-assign]
    out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-claim-f2-sh"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq-f2-sh"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        ),
        actor=agent_actor,
    )
    assert out.status == "committed"
    assert recorded_specs, "expected acquire_specs to be called"
    claim_locks = recorded_specs[0]
    gather_entries = [(rank, mode) for rank, _name, mode in claim_locks if rank == 60]
    assert gather_entries == [(60, "exclusive")]
    # Strictly ascending rank order must hold.
    ranks = [rank for rank, _name, _mode in claim_locks]
    assert ranks == sorted(ranks)


def test_t1_f2_gpu_claim_replans_if_gather_arms_between_preread_and_lock(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    task_id = _submit_task(proj, cli_actor, tx_id="tx-sub-f2-race")
    other_task_id = _submit_task(proj, cli_actor, tx_id="tx-sub-f2-other")
    mach = kernel.MachineName("gpu-a")

    claims_svc = proj._services().execution_claim_service
    orig_read = claims_svc._gathers.read_gather_slot
    read_calls = 0

    armed_slot = GatherSlotSnapshot(
        machine_name=mach,
        phase="ARMING",
        rev=kernel.Revision(1),
        op_id=kernel.OperationId("op-arm-race"),
        gather_id=kernel.GatherId("g-race"),
        arming_old_target=None,
        arming_new_target=GatherTargetRef(
            task_id=other_task_id,
            group_name=None,
            gather_id=kernel.GatherId("g-race"),
            generation=kernel.Generation(1),
        ),
        active_target=None,
        generation=1,
        requested_gpus=2,
        updated_at=kernel.format_utc_seconds(datetime.now(timezone.utc)),
    )

    def racing_read(machine_name, *, ensure_durable: bool = False):
        nonlocal read_calls
        read_calls += 1
        # First pre-read sees IDLE; locked re-read (ensure_durable=True) sees ARMING for another task.
        if read_calls == 1:
            return orig_read(machine_name, ensure_durable=ensure_durable)
        return armed_slot

    claims_svc._gathers.read_gather_slot = racing_read  # type: ignore[method-assign]

    recorded_gather_modes: list[str] = []
    orig_acquire = claims_svc._locks.acquire_specs

    def spy_acquire(specs):
        for s in specs:
            if s.key.rank == 60:
                recorded_gather_modes.append(s.mode)
        return orig_acquire(specs)

    claims_svc._locks.acquire_specs = spy_acquire  # type: ignore[method-assign]

    out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-claim-f2-race"),
            machine_name=mach,
            acquisition_id=kernel.AcquisitionId("acq-f2-race"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        ),
        actor=agent_actor,
    )
    # Held GATHER(60, EX), observed ARMING for another task under lock, and rejected cleanly.
    assert recorded_gather_modes == ["exclusive"]
    assert out.status == "rejected"


def test_t1_f2_gpu_claim_replans_when_idle_transitions_to_active_under_lock(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    task_id = _submit_task(proj, cli_actor, tx_id="tx-sub-f2-act")
    other_task_id = _submit_task(proj, cli_actor, tx_id="tx-sub-f2-act-other")
    mach = kernel.MachineName("gpu-a")

    claims_svc = proj._services().execution_claim_service
    orig_read = claims_svc._gathers.read_gather_slot
    read_calls: list[bool] = []

    active_slot = GatherSlotSnapshot(
        machine_name=mach,
        phase="ACTIVE",
        rev=kernel.Revision(2),
        op_id=kernel.OperationId("op-act-race"),
        gather_id=kernel.GatherId("g-act"),
        arming_old_target=None,
        arming_new_target=None,
        active_target=GatherTargetRef(
            task_id=other_task_id,
            group_name=None,
            gather_id=kernel.GatherId("g-act"),
            generation=kernel.Generation(1),
        ),
        generation=1,
        requested_gpus=2,
        updated_at=kernel.format_utc_seconds(datetime.now(timezone.utc)),
    )

    def racing_read(machine_name, *, ensure_durable: bool = False):
        read_calls.append(ensure_durable)
        # First pre-read observes IDLE; subsequent reads observe ACTIVE targeting other_task_id.
        if len(read_calls) == 1:
            return orig_read(machine_name, ensure_durable=ensure_durable)
        return active_slot

    claims_svc._gathers.read_gather_slot = racing_read  # type: ignore[method-assign]

    acquired_plans: list[list[tuple[int, str, str]]] = []
    orig_acquire = claims_svc._locks.acquire_specs

    def spy_acquire(specs):
        acquired_plans.append([(s.key.rank, s.key.path.name, s.mode) for s in specs])
        return orig_acquire(specs)

    claims_svc._locks.acquire_specs = spy_acquire  # type: ignore[method-assign]

    out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-claim-f2-act"),
            machine_name=mach,
            acquisition_id=kernel.AcquisitionId("acq-f2-act"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        ),
        actor=agent_actor,
    )
    # Attempt 1 saw IDLE -> locked {task_id, gather(EX)} -> reread durable ACTIVE -> replanned.
    # Attempt 2 locked {task_id, other_task_id} in sorted order -> gather(EX) -> reread durable ACTIVE.
    # Filter to claim-level lock plans (starting with SCHEMA rank 10), ignoring inner rank-81 dirty-scope touches.
    claim_plans = [p for p in acquired_plans if any(r == 10 for r, _n, _m in p)]
    assert len(claim_plans) == 2
    assert read_calls[:4] == [False, True, False, True]
    for plan in claim_plans:
        ranks = [r for r, _n, _m in plan]
        assert ranks == sorted(ranks)
        assert [(r, m) for r, _n, m in plan if r == 60] == [(60, "exclusive")]
    first_tasks = sorted(n for r, n, _m in claim_plans[0] if r == 50)
    second_tasks = sorted(n for r, n, _m in claim_plans[1] if r == 50)
    assert first_tasks == [f"{task_id.value}.lock"]
    assert second_tasks == sorted([f"{task_id.value}.lock", f"{other_task_id.value}.lock"])
    # Because the other task is queued/ineligible for active Gather, competitor clears/commits or rejects cleanly.
    assert out.status in {"committed", "rejected"}


# ---------------------------------------------------------------------------
# T1-F3: Dependency admission must read prerequisite Tasks with ensure_durable=True
# ---------------------------------------------------------------------------


def test_t1_f3_dependency_readiness_requires_durable_prerequisite_read(tmp_path: Path) -> None:
    proj, cli_actor, _agent_actor = _setup_store(tmp_path)
    prereq_id = _submit_task(
        proj, cli_actor, tx_id="tx-sub-f3-prereq", lane=kernel.Lane.CPU, requested_gpus=0, requested_cpus=1
    )
    child_id = _submit_task(
        proj,
        cli_actor,
        tx_id="tx-sub-f3-child",
        lane=kernel.Lane.CPU,
        requested_gpus=0,
        requested_cpus=1,
        depends_on=(prereq_id,),
    )
    claims_svc = proj._services().execution_claim_service
    child_task = claims_svc._tasks.read_task(child_id, ensure_durable=True)
    assert child_task is not None

    seen_calls: list[tuple[kernel.TaskId, bool]] = []
    orig_read_task = claims_svc._tasks.read_task

    def spy_read_task(task_id: kernel.TaskId, *, ensure_durable: bool = False):
        seen_calls.append((task_id, ensure_durable))
        if task_id == prereq_id and ensure_durable:
            raise kernel.FailClosedError("undurable_prereq", "simulated undurable dir fsync")
        return orig_read_task(task_id, ensure_durable=ensure_durable)

    claims_svc._tasks.read_task = spy_read_task  # type: ignore[method-assign]

    reason = claims_svc._check_dependency_readiness(child_task)
    assert (prereq_id, True) in seen_calls
    assert reason is not None
    assert reason.code == "dependency_blocked"


# ---------------------------------------------------------------------------
# T1-F4: before_replace must execute inside namespace lock right before os.replace
# ---------------------------------------------------------------------------


def test_t1_f4_before_replace_runs_inside_namespace_lock_and_aborts_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "lease.json"
    target.write_bytes(b'{"seq": 1}')

    events: list[str] = []
    orig_ns_lock = storage.store._namespace_entry_lock
    orig_verify_parent = storage.store._verify_pinned_parent_before_mutation
    orig_replace = storage.store.os.replace

    from contextlib import contextmanager

    @contextmanager
    def tracked_ns_lock(parent_stat, leaf_bytes):
        events.append("ns_lock_enter")
        try:
            with orig_ns_lock(parent_stat, leaf_bytes):
                yield
        finally:
            events.append("ns_lock_exit")

    def tracked_verify_parent(*args, **kwargs):
        events.append("verify_parent")
        return orig_verify_parent(*args, **kwargs)

    def tracked_replace(*args, **kwargs):
        events.append("os_replace")
        return orig_replace(*args, **kwargs)

    monkeypatch.setattr(storage.store, "_namespace_entry_lock", tracked_ns_lock)
    monkeypatch.setattr(storage.store, "_verify_pinned_parent_before_mutation", tracked_verify_parent)
    monkeypatch.setattr(storage.store.os, "replace", tracked_replace)

    def abort_hook(_tmp_stat: Any) -> None:
        events.append("before_replace")
        raise RuntimeError("safe_deadline_expired")

    with pytest.raises(RuntimeError, match="safe_deadline_expired"):
        storage.store.atomic_replace_bytes(target, b'{"seq": 2}', before_replace=abort_hook)

    assert events[:4] == ["ns_lock_enter", "verify_parent", "before_replace", "ns_lock_exit"]
    assert "os_replace" not in events
    assert target.read_bytes() == b'{"seq": 1}'


def test_t1_f4_renew_lease_rechecks_safe_deadline_inside_before_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now_box = [datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)]
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: now_box[0])
    task_id = _submit_task(proj, cli_actor, tx_id="tx-sub-f4", lane=kernel.Lane.CPU, requested_gpus=0, requested_cpus=1)

    obs = _make_obs("obs-f4", now_box[0])
    claim_out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-claim-f4"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq-f4"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
            lease_ttl_seconds=60.0,
            updated_at=now_box[0],
            now_monotonic=100.0,
        ),
        actor=agent_actor,
    )
    assert claim_out.status == "committed"
    assert claim_out.active_claim is not None
    assert claim_out.lease is not None

    # Move clock near the deadline (55s into 60s lease) so obs stays fresh when we stall 6s past it.
    now_box[0] = now_box[0] + timedelta(seconds=55)
    orig_verify = storage.store._verify_pinned_parent_before_mutation

    def stall_past_deadline(*args, **kwargs):
        res = orig_verify(*args, **kwargs)
        now_box[0] = now_box[0] + timedelta(seconds=6)
        return res

    monkeypatch.setattr(storage.store, "_verify_pinned_parent_before_mutation", stall_past_deadline)

    renew_out = proj.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=task_id,
            attempt_id=claim_out.active_claim.attempt_id,
            fencing_token=claim_out.active_claim.fencing_token,
            acquisition_id=claim_out.active_claim.acquisition_id,
            machine_name=kernel.MachineName("gpu-a"),
            clock_observation=_make_obs("obs-f4-renew", now_box[0], mono=101.0),
            lease_ttl_seconds=60.0,
            now_monotonic=101.0,
        ),
        actor=agent_actor,
    )
    assert renew_out.status == "rejected"
    assert renew_out.reason is not None
    assert renew_out.reason.code == "lease_expired"

    persisted = read_task_lease(
        proj.layout,
        storage=proj._storage,
        task_id=task_id,
        fencing_token=claim_out.active_claim.fencing_token,
    )
    assert persisted is not None
    assert persisted.lease_seq == 1


# ---------------------------------------------------------------------------
# T1-F9: Registration renewal must not regress newer lease timestamps
# ---------------------------------------------------------------------------


def test_t1_f9_registration_renewal_ignores_older_timestamps(tmp_path: Path) -> None:
    proj, cli_actor, _agent_actor = _setup_store(tmp_path)
    mach = kernel.MachineName("gpu-a")
    rt = kernel.RuntimeId(_RT_A)
    gen = kernel.Incarnation(_GEN_A)

    t_base = datetime.now(timezone.utc).replace(microsecond=0)
    t_new = t_base + timedelta(hours=2)
    t_old = t_base + timedelta(hours=1, minutes=50)

    newer = proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=mach,
            runtime_id=rt,
            registration_generation=gen,
            lease_ttl_seconds=120.0,
            now_utc=t_new,
        ),
        actor=cli_actor,
    )
    assert newer.status == "renewed"
    assert newer.record is not None
    rev_after_new = newer.record.rev.value

    stale = proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=mach,
            runtime_id=rt,
            registration_generation=gen,
            lease_ttl_seconds=60.0,
            now_utc=t_old,
        ),
        actor=cli_actor,
    )
    assert stale.status == "renewed"
    assert stale.record is not None
    assert stale.record.last_renewed_at == newer.record.last_renewed_at
    assert stale.record.lease_expires_at == newer.record.lease_expires_at
    assert stale.record.updated_at == newer.record.updated_at
    assert stale.record.rev.value == rev_after_new

    # Explicit matching expected_revision with a stale timestamp still preserves newer timestamps without bumping rev.
    stale_with_rev = proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=mach,
            runtime_id=rt,
            registration_generation=gen,
            lease_ttl_seconds=60.0,
            now_utc=t_old,
            expected_revision=kernel.ExpectedRevision(newer.record.rev),
        ),
        actor=cli_actor,
    )
    assert stale_with_rev.status == "renewed"
    assert stale_with_rev.record is not None
    assert stale_with_rev.record.last_renewed_at == newer.record.last_renewed_at
    assert stale_with_rev.record.lease_expires_at == newer.record.lease_expires_at
    assert stale_with_rev.record.updated_at == newer.record.updated_at
    assert stale_with_rev.record.rev.value == rev_after_new

    # Older now_utc with a longer TTL that extends lease_expires_at keeps newer last_renewed_at and updated_at
    # while advancing lease_expires_at.
    extended = proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=mach,
            runtime_id=rt,
            registration_generation=gen,
            lease_ttl_seconds=1800.0,
            now_utc=t_old,
        ),
        actor=cli_actor,
    )
    assert extended.status == "renewed"
    assert extended.record is not None
    assert extended.record.last_renewed_at == newer.record.last_renewed_at
    assert extended.record.updated_at == newer.record.updated_at
    assert kernel.parse_utc_strict(extended.record.lease_expires_at) > kernel.parse_utc_strict(
        newer.record.lease_expires_at
    )
    assert extended.record.rev.value == rev_after_new + 1


def test_t1_f9_registration_renewal_does_not_regress_fractional_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    proj, cli_actor, _agent_actor = _setup_store(tmp_path)
    mach = kernel.MachineName("gpu-a")
    rt = kernel.RuntimeId(_RT_A)
    gen = kernel.Incarnation(_GEN_A)

    base = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=2)
    frac_ts = base.strftime("%Y-%m-%dT%H:%M:%S.500Z")
    frac_exp = (base + timedelta(seconds=120)).strftime("%Y-%m-%dT%H:%M:%S.500Z")

    reg_store = proj._registration_store
    cur = reg_store.read_machine_registration(mach, ensure_durable=True)
    assert cur is not None
    frac_rec = replace(cur, last_renewed_at=frac_ts, lease_expires_at=frac_exp, updated_at=frac_ts)
    monkeypatch.setattr(reg_store, "_read_cell", lambda *_a, **_kw: frac_rec)

    # Candidate now_utc has the same whole second + .900s, which _now_and_expiry truncates to .000Z (< .500Z).
    out = proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=mach,
            runtime_id=rt,
            registration_generation=gen,
            lease_ttl_seconds=120.0,
            now_utc=base.replace(microsecond=900_000),
        ),
        actor=cli_actor,
    )
    assert out.status == "renewed"
    assert out.record is not None
    assert out.record.last_renewed_at == frac_ts
    assert out.record.lease_expires_at == frac_exp
    assert out.record.updated_at == frac_ts
    assert out.record.rev.value == cur.rev.value
