"""Regression tests for Round-2 Audit Fix Track R2-C1 (C2-3..C2-7, C2-12, C2-13, A2-4)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project.cleanup import CleanupPrepareRequest
from qqtools.plugins.qexp.project.execution_claim import (
    AuthorizeLaunchRequest,
    CommitClaimRequest,
    _validate_clock_observation_for_lease,
)
from qqtools.plugins.qexp.project.execution_lifecycle import (
    CommitTerminationRequest,
    ExpirePrelaunchRequest,
    SyncRunningRequest,
)
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RetireMachineRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import PlacementMode, SubmissionItemInput, SubmissionRequest, TaskPlacement

_RT_A = "a" * 64
_RT_B = "b" * 64
_GEN_A = "0123456789abcdef0123456789abcdef"
_GEN_B = "fedcba9876543210fedcba9876543210"
_BOOT_SAME = "11111111-1111-4111-8111-111111111111"
_HOST_A = "host-a"


def _setup_store(
    tmp_path: Path,
    *,
    machine_name: str = "gpu-a",
    runtime_id: str = _RT_A,
    reg_gen: str = _GEN_A,
    register: bool = True,
    now_fn=None,
) -> tuple[ProjectStore, kernel.VerifiedActor, kernel.VerifiedActor]:
    shared = tmp_path / "shared"
    dstore = storage.DurableStore()
    proj = ProjectStore(
        shared,
        storage=dstore,
        now_fn=now_fn or (lambda: datetime.now(timezone.utc)),
    )
    mach = kernel.MachineName(machine_name)
    rt = kernel.RuntimeId(runtime_id)
    gen = kernel.Incarnation(reg_gen)
    cli_actor = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=mach)
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=mach,
        runtime_id=rt,
        executor_epoch=kernel.Epoch(1),
        registration_generation=gen,
    )
    proj.initialize_project(actor=cli_actor, project_id=kernel.ProjectId("proj-r2-c1"))
    if register:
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
    provider: kernel.ClockProviderKind = kernel.ClockProviderKind.CHRONY,
    err: float = 0.010,
    drift: float = 0.0001,
    margin: float = 0.0,
) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=provider,
        observed_at=observed_at,
        monotonic_observed_at=mono,
        boot_id=kernel.BootId(boot_id),
        lower_error_seconds=-err,
        upper_error_seconds=err,
        max_drift_rate=drift,
        provider_margin_seconds=margin,
    )


def _make_item(
    task_id: kernel.TaskId,
    *,
    name: str = "r2-task",
    machines: tuple[str, ...] = ("gpu-a",),
    command: tuple[str, ...] = ("true",),
) -> SubmissionItemInput:
    placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=tuple(kernel.MachineName(m) for m in machines))
    return SubmissionItemInput(
        task_id=task_id,
        name=name,
        command=command,
        working_directory="/tmp",
        lane=kernel.Lane.CPU,
        requested_gpus=0,
        requested_cpus=1,
        placement=placement,
    )


def _submit_one(
    proj: ProjectStore,
    actor: kernel.VerifiedActor,
    *,
    task_id: kernel.TaskId,
    machines: tuple[str, ...] = ("gpu-a",),
    op_id: str | None = None,
    idem_key: str | None = None,
    command: tuple[str, ...] = ("true",),
):
    req = SubmissionRequest(
        items=(_make_item(task_id, machines=machines, command=command),),
        operation_id=kernel.OperationId(op_id) if op_id else None,
        idempotency_key=idem_key,
    )
    prep = proj.prepare_submission(req, actor=actor)
    return proj.continue_submission(prep.operation_id, kernel.ExpectedRevision(prep.prepared_rev), actor=actor)


def _make_consumed_attempt(
    proj: ProjectStore,
    cli_actor: kernel.VerifiedActor,
    agent_actor: kernel.VerifiedActor,
    *,
    task_id: kernel.TaskId,
) -> tuple[kernel.AttemptId, kernel.FencingToken, kernel.LaunchClaimant]:
    _submit_one(proj, cli_actor, task_id=task_id)
    now = datetime.now(timezone.utc)
    claim_out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId(f"tx-claim-{task_id.value}"),
            machine_name=agent_actor.machine_name,
            acquisition_id=kernel.AcquisitionId(f"acq_{task_id.value}"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_make_obs("obs_claim_1", now),
            lease_ttl_seconds=120.0,
            updated_at=now,
        ),
        actor=agent_actor,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None
    attempt_id = claim_out.active_claim.attempt_id
    fencing_token = claim_out.active_claim.fencing_token
    launch_id = kernel.LaunchId(f"ln_{task_id.value}")
    auth_out = proj.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=kernel.TxId(f"tx-auth-{task_id.value}"),
            attempt_id=attempt_id,
            fencing_token=fencing_token,
            machine_name=agent_actor.machine_name,
            acquisition_id=kernel.AcquisitionId(f"acq_{task_id.value}"),
            launch_id=launch_id,
            caller_clock=_make_obs("obs_auth_1", now),
            updated_at=now,
        ),
        actor=agent_actor,
    )
    assert auth_out.status == "authorized"
    claimant = kernel.LaunchClaimant(
        project_id=kernel.ProjectId("proj-r2-c1"),
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        acquisition_id=kernel.AcquisitionId(f"acq_{task_id.value}"),
        runtime_id=agent_actor.runtime_id,
        binding_gen=agent_actor.registration_generation,
        host_id=kernel.HostId(_HOST_A),
        launch_id=launch_id,
        runner_nonce=kernel.Nonce("1234567890abcdef"),
        boot_id=kernel.BootId(_BOOT_SAME),
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=999,
    )
    runner_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.RUNNER,
        machine_name=agent_actor.machine_name,
        runtime_id=agent_actor.runtime_id,
        registration_generation=agent_actor.registration_generation,
    )
    consume_out = proj.consume_launch(
        claimant,
        actor=runner_actor,
        updated_at=now,
    )
    assert consume_out.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED
    return attempt_id, fencing_token, claimant


def test_c2_3_small_wall_clock_rollback_blocks_expired_lease_auth() -> None:
    base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    obs = _make_obs("obs_rb", base, mono=100.0, boot_id=_BOOT_SAME, err=0.010, drift=0.0001, margin=0.0)
    policy = kernel.LeasePolicy(max_clock_skew_seconds=1.0)
    expires_at = base + timedelta(seconds=2.0)

    # Monotonic elapsed = 2.300s (expired), wall elapsed = 1.800s (rolled back 0.500s < max_clock_skew_seconds).
    reason, bound = _validate_clock_observation_for_lease(
        obs,
        policy,
        now_dt=base + timedelta(seconds=1.800),
        now_monotonic=102.300,
        current_boot_id=_BOOT_SAME,
    )
    assert reason is None
    assert bound is not None
    assert bound >= 0.510
    assert not kernel.is_bounded_lease_current(expires_at, bound, now_utc=base + timedelta(seconds=1.800))


def test_c2_3_explicit_updated_at_with_now_monotonic_enforces_rollback(tmp_path: Path) -> None:
    base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cur_boot = storage.current_process_scope().boot_id
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: base)
    task_id = kernel.TaskId("c203task0001")
    _submit_one(proj, cli_actor, task_id=task_id)

    claim_obs = _make_obs("obs_c203_c", base, mono=100.0, boot_id=cur_boot, err=0.010, drift=0.0001, margin=0.0)
    claim_out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-claim-c203"),
            machine_name=agent_actor.machine_name,
            acquisition_id=kernel.AcquisitionId("acq_c203"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=claim_obs,
            lease_ttl_seconds=1.5,
            updated_at=base,
            now_monotonic=100.0,
        ),
        actor=agent_actor,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None

    auth_out = proj.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-auth-c203"),
            attempt_id=claim_out.active_claim.attempt_id,
            fencing_token=claim_out.active_claim.fencing_token,
            machine_name=agent_actor.machine_name,
            acquisition_id=kernel.AcquisitionId("acq_c203"),
            launch_id=kernel.LaunchId("ln_c203"),
            caller_clock=claim_obs,
            updated_at=base + timedelta(seconds=1),
            now_monotonic=101.800,
        ),
        actor=agent_actor,
    )
    assert auth_out.status == "rejected"
    assert auth_out.reason is not None and auth_out.reason.code == "clock_wall_rollback"


def test_c2_6_concurrent_rank_reservation_reuses_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj, cli_actor, _ = _setup_store(tmp_path)
    t1 = kernel.TaskId("c206race0001")
    req = SubmissionRequest(
        items=(_make_item(t1, name="race"),),
        operation_id=kernel.OperationId("op_c206_race"),
        idempotency_key="idem-c206-race",
    )
    prep = proj.prepare_submission(req, actor=cli_actor)
    svc = proj._services().submission_service
    orig_create = svc._storage.create_if_absent_json

    def _simulate_winner_race(path: Path, value, **kwargs):
        orig_create(
            path,
            {
                "schema_format": 7,
                "kind": "submission_rank_reservation",
                "op_id": prep.operation_id.value,
                "position_intent": "back",
                "start": 42,
                "end": 42,
                "count": 1,
                "rev": 1,
            },
            **kwargs,
        )
        raise storage.AlreadyExistsError(f"already exists: {path}")

    monkeypatch.setattr(svc._storage, "create_if_absent_json", _simulate_winner_race)
    rng = svc._reserve_or_load_rank_range(prep.manifest, item_count=1, actor=cli_actor, mutation_fence=None)
    assert (rng.start, rng.end) == (42, 42)


def test_c2_4_retire_machine_enforces_lease_policy_provider_and_margin(tmp_path: Path) -> None:
    base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    proj, cli_a, _ = _setup_store(tmp_path, now_fn=lambda: base)
    proj.save_lease_policy(
        kernel.LeasePolicy(
            ttl_seconds=120,
            max_clock_skew_seconds=1.0,
            clock_provider_margin_seconds=0.400,
            clock_provider_priority=(kernel.ClockProviderKind.CHRONY,),
        ),
        actor=cli_a,
    )
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("gpu-b"),
            runtime_id=kernel.RuntimeId(_RT_B),
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId("host-b"),
            registration_generation=kernel.Incarnation(_GEN_B),
            lease_ttl_seconds=10.0,
            now_utc=base,
        ),
        actor=cli_a,
    )
    bad_prov_obs = _make_obs(
        "obs_ret_bad",
        base + timedelta(seconds=20),
        mono=120.0,
        provider=kernel.ClockProviderKind.LINUX_ADJTIMEX,
        err=0.010,
        drift=0.0,
        margin=0.0,
    )
    preview_bad = proj._registration_store.inspect_retirement_evidence(
        kernel.MachineName("gpu-b"),
        reclaimer_clock=bad_prov_obs,
        now_utc=base + timedelta(seconds=20),
        now_monotonic=120.0,
    )
    assert not preview_bad.can_retire
    with pytest.raises(kernel.ConflictError) as exc_prov:
        proj.retire_machine(
            RetireMachineRequest(
                machine_name=kernel.MachineName("gpu-b"),
                expected_generation=kernel.Incarnation(_GEN_B),
                reason="test_bad_provider",
                now_utc=base + timedelta(seconds=20),
                now_monotonic=120.0,
            ),
            reclaimer_clock=bad_prov_obs,
            actor=cli_a,
        )
    assert exc_prov.value.code == "reclaimer_clock_provider_disallowed"

    # With zero-margin observation at expiry + 0.3s, policy margin 0.4s blocks both preview and apply.
    early_ret_obs = _make_obs(
        "obs_ret_early",
        base + timedelta(seconds=10, milliseconds=300),
        mono=110.300,
        provider=kernel.ClockProviderKind.CHRONY,
        err=0.010,
        drift=0.0,
        margin=0.0,
    )
    preview_early = proj._registration_store.inspect_retirement_evidence(
        kernel.MachineName("gpu-b"),
        reclaimer_clock=early_ret_obs,
        now_utc=base + timedelta(seconds=10, milliseconds=300),
        now_monotonic=110.300,
    )
    assert not preview_early.can_retire
    with pytest.raises(kernel.ConflictError) as exc_early:
        proj.retire_machine(
            RetireMachineRequest(
                machine_name=kernel.MachineName("gpu-b"),
                expected_generation=kernel.Incarnation(_GEN_B),
                reason="test_early_margin",
                now_utc=base + timedelta(seconds=10, milliseconds=300),
                now_monotonic=110.300,
            ),
            reclaimer_clock=early_ret_obs,
            actor=cli_a,
        )
    assert exc_early.value.code == "registration_lease_not_expired"


def test_c2_4_expire_prelaunch_enforces_project_policy_provider_and_margin(tmp_path: Path) -> None:
    base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: base)
    proj.save_lease_policy(
        kernel.LeasePolicy(
            ttl_seconds=120,
            max_clock_skew_seconds=1.0,
            clock_provider_margin_seconds=0.400,
            clock_provider_priority=(kernel.ClockProviderKind.CHRONY,),
        ),
        actor=cli_actor,
    )
    task_id = kernel.TaskId("c204task0001")
    _submit_one(proj, cli_actor, task_id=task_id)

    holder_obs = _make_obs("obs_h", base, mono=100.0, err=0.010, drift=0.0, margin=0.010)
    claim_out = proj.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-claim-c204"),
            machine_name=agent_actor.machine_name,
            acquisition_id=kernel.AcquisitionId("acq_c204"),
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=holder_obs,
            lease_ttl_seconds=10.0,
            updated_at=base,
        ),
        actor=agent_actor,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None
    attempt_id = claim_out.active_claim.attempt_id
    fencing_token = claim_out.active_claim.fencing_token
    other_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=kernel.MachineName("gpu-b"),
        runtime_id=kernel.RuntimeId(_RT_B),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation(_GEN_B),
    )

    # Disallowed provider rejected before expiry check.
    disallowed_obs = _make_obs(
        "obs_bad_prov",
        base + timedelta(seconds=20),
        mono=120.0,
        provider=kernel.ClockProviderKind.LINUX_ADJTIMEX,
        err=0.010,
        drift=0.0,
        margin=0.0,
    )
    with pytest.raises(kernel.ConflictError) as exc_prov:
        proj.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=task_id,
                attempt_id=attempt_id,
                fencing_token=fencing_token,
                expired_at=base + timedelta(seconds=20),
                now_monotonic=120.0,
            ),
            reclaimer_clock=disallowed_obs,
            actor=other_actor,
        )
    assert exc_prov.value.code == "reclaimer_clock_provider_disallowed"

    # Zero-margin observation at expiry + 0.300s (fractional UTC string, NOT truncated)
    # must fail against policy margin 0.400s (required >= expiry + 0.420s).
    early_obs = _make_obs(
        "obs_early",
        base + timedelta(seconds=10.300),
        mono=110.300,
        provider=kernel.ClockProviderKind.CHRONY,
        err=0.010,
        drift=0.0,
        margin=0.0,
    )
    with pytest.raises(kernel.ConflictError) as exc_early:
        proj.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=task_id,
                attempt_id=attempt_id,
                fencing_token=fencing_token,
                expired_at="2026-06-01T12:00:10.300Z",
                now_monotonic=110.300,
            ),
            reclaimer_clock=early_obs,
            actor=other_actor,
        )
    assert exc_early.value.code == "lease_not_expired"

    # Observation well past expiry + holder_bound(0.020) + policy_margin(0.400) + err(0.010) succeeds.
    late_obs = _make_obs(
        "obs_late",
        base + timedelta(seconds=12),
        mono=112.0,
        provider=kernel.ClockProviderKind.CHRONY,
        err=0.010,
        drift=0.0,
        margin=0.0,
    )
    res = proj.expire_prelaunch_claim(
        ExpirePrelaunchRequest(
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=fencing_token,
            expired_at=base + timedelta(seconds=12),
            now_monotonic=112.0,
        ),
        reclaimer_clock=late_obs,
        actor=other_actor,
    )
    assert res.status == "expired"


def test_c2_5_sync_running_and_termination_signal_fence_live_agent_holder(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    task_id = kernel.TaskId("c205task0001")
    attempt_id, fencing_token, claimant = _make_consumed_attempt(proj, cli_actor, agent_actor, task_id=task_id)

    stale_agent = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=kernel.MachineName("gpu-a"),
        runtime_id=kernel.RuntimeId(_RT_B),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation(_GEN_B),
    )
    proc = kernel.ProcessIdentity(
        host_id=kernel.HostId(_HOST_A),
        boot_id=kernel.BootId(_BOOT_SAME),
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=999,
        process_group_id=12345,
        process_group_start_ticks=999,
    )
    sync_req = SyncRunningRequest(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        process_identity=proc,
        launch_claimant=claimant,
    )
    with pytest.raises(kernel.ConflictError) as exc_sync:
        proj.sync_running_attempt(sync_req, actor=stale_agent)
    assert exc_sync.value.code == "claim_holder_mismatch"

    # Matching holder succeeds.
    assert proj.sync_running_attempt(sync_req, actor=agent_actor).status == "committed"

    term_req = CommitTerminationRequest(
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=fencing_token,
        decision_id="term-dec-1",
        signal_digest=kernel.Digest("1" * 64),
        process_identity=proc,
        signal=15,
    )
    with pytest.raises(kernel.ConflictError) as exc_term:
        proj.commit_termination_signal(term_req, actor=stale_agent)
    assert exc_term.value.code == "claim_holder_mismatch"

    # Matching holder succeeds.
    assert proj.commit_termination_signal(term_req, actor=agent_actor).status == "committed"


def test_c2_6_prepared_submission_replay_reuses_durable_rank_reservation(tmp_path: Path) -> None:
    proj, cli_actor, _ = _setup_store(tmp_path)
    t1 = kernel.TaskId("c206task0001")
    t2 = kernel.TaskId("c206task0002")
    req = SubmissionRequest(
        items=(
            _make_item(t1, name="t1"),
            _make_item(t2, name="t2"),
        ),
        operation_id=kernel.OperationId("op_c206_replay"),
        idempotency_key="idem-c206",
    )
    prep = proj.prepare_submission(req, actor=cli_actor)

    class _Boom(RuntimeError):
        pass

    def _fail_before_commit(point: str) -> None:
        if point == "before_manifest_commit":
            raise _Boom("simulated crash")

    with pytest.raises(_Boom):
        proj._services().submission_service.continue_submission(
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=cli_actor,
            failpoint=_fail_before_commit,
        )

    # Replay MUST reuse the exact same reserved queue ranks and commit cleanly.
    res = proj.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=cli_actor,
    )
    assert res.status == "committed"
    assert res.allocated_rank_range == {"start": 1, "end": 2}
    assert proj.reader.read_task(t1).scheduling.queue_rank == 1
    assert proj.reader.read_task(t2).scheduling.queue_rank == 2


def test_c2_7_multi_machine_gpu_and_gpu_1_lock_order(tmp_path: Path) -> None:
    proj, cli_actor, _ = _setup_store(tmp_path, machine_name="gpu", runtime_id=_RT_A, reg_gen=_GEN_A)
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("gpu-1"),
            runtime_id=kernel.RuntimeId(_RT_B),
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId("host-b"),
            registration_generation=kernel.Incarnation(_GEN_B),
            lease_ttl_seconds=3600.0,
        ),
        actor=cli_actor,
    )
    res = _submit_one(proj, cli_actor, task_id=kernel.TaskId("c207task0001"), machines=("gpu", "gpu-1"))
    assert res.status == "committed"


@pytest.mark.parametrize("require_registered_actor", [False, True])
def test_c2_12_cross_machine_prepared_replay_preserves_o1_local_exemption(
    tmp_path: Path, require_registered_actor: bool
) -> None:
    # Machine A prepares an explicit self-targeted submission while its registration is absent (O1).
    proj, cli_a, _ = _setup_store(tmp_path, machine_name="gpu-a", register=False)
    cli_b = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=kernel.MachineName("gpu-b"))
    task_id = kernel.TaskId("c212task0001")
    req = SubmissionRequest(
        items=(_make_item(task_id, name="self-target", machines=("gpu-a",)),),
        operation_id=kernel.OperationId("op_c212"),
        idempotency_key="idem-c212",
    )
    prep = proj.prepare_submission(req, actor=cli_a)
    # Machine B replays the PREPARED submission; O1 exemption must still apply to original submitter gpu-a.
    res = proj.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=cli_b,
        require_registered_actor=require_registered_actor,
    )
    assert res.status == "committed"
    assert res.task_ids == (task_id,)


def test_c2_13_retired_remote_target_persists_aborted_reason_before_raising(tmp_path: Path) -> None:
    proj, cli_a, _ = _setup_store(tmp_path, machine_name="gpu-a", register=True)
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=kernel.MachineName("gpu-b"),
            runtime_id=kernel.RuntimeId(_RT_B),
            shared_root=proj.layout.shared_root,
            host_id=kernel.HostId("host-b"),
            registration_generation=kernel.Incarnation(_GEN_B),
            lease_ttl_seconds=3600.0,
        ),
        actor=cli_a,
    )
    task_id = kernel.TaskId("c213task0001")
    req = SubmissionRequest(
        items=(_make_item(task_id, name="remote-target", machines=("gpu-b",)),),
        operation_id=kernel.OperationId("op_c213"),
        idempotency_key="idem-c213",
    )
    prep = proj.prepare_submission(req, actor=cli_a)
    future = datetime.now(timezone.utc) + timedelta(hours=2)
    proj.retire_machine(
        RetireMachineRequest(
            machine_name=kernel.MachineName("gpu-b"),
            expected_generation=kernel.Incarnation(_GEN_B),
            reason="retired_for_test",
            now_utc=future,
            now_monotonic=100.0,
        ),
        reclaimer_clock=_make_obs("obs_ret", future, mono=100.0),
        actor=cli_a,
    )
    with pytest.raises(kernel.ConflictError) as exc:
        proj.continue_submission(prep.operation_id, kernel.ExpectedRevision(prep.prepared_rev), actor=cli_a)
    assert exc.value.code == "unregistered_target_machine"
    manifest = proj._submission_pages.read_manifest(prep.operation_id, ensure_durable=True)
    assert manifest is not None
    assert manifest.state == "ABORTED"
    assert manifest.aborted_reason == "unregistered_target_machine"


def test_a2_4_cleanup_prepare_revalidates_older_than_cutoff_under_lock(tmp_path: Path) -> None:
    proj, cli_actor, agent_actor = _setup_store(tmp_path)
    task_id = kernel.TaskId("a204task0001")
    attempt_id, fencing_token, _ = _make_consumed_attempt(proj, cli_actor, agent_actor, task_id=task_id)
    now = datetime.now(timezone.utc)
    from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest

    term = proj.commit_terminal(
        CommitTerminalRequest(
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=fencing_token,
            terminal_phase="succeeded",
            completed_at=now,
            exit_code=0,
        ),
        actor=agent_actor,
    )
    assert term.status == "committed"

    old_cutoff = kernel.format_utc_seconds(now - timedelta(days=30))
    with pytest.raises(kernel.ConflictError) as exc:
        proj.prepare_task_cleanup(
            CleanupPrepareRequest(task_id=task_id, older_than_cutoff_utc=old_cutoff),
            actor=cli_actor,
        )
    assert exc.value.code == "not_older_than_cutoff"

    future_cutoff = kernel.format_utc_seconds(now + timedelta(minutes=1))
    prepared = proj.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=task_id, older_than_cutoff_utc=future_cutoff),
        actor=cli_actor,
    )
    assert prepared.task_id == task_id
