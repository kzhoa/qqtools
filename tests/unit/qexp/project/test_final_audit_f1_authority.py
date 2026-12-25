"""Targeted unit tests for Astra High Final Audit Track F1 (C1-C7, C12, R10)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project.config import (
    MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS,
    MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS,
    LaunchHandoffPolicy,
)
from qqtools.plugins.qexp.project.execution_claim import (
    AuthorizeLaunchRequest,
    CloseUnconsumedLaunchRequest,
    CommitClaimRequest,
    RenewLeaseRequest,
    _validate_clock_observation_for_lease,
)
from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest
from qqtools.plugins.qexp.project.group_cell import GroupCellStore
from qqtools.plugins.qexp.project.group_control import GroupWorkerUpdateRequest
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.lease import (
    TaskLeaseRecord,
    claim_holder_matches_actor,
    is_live_agent_actor,
    read_task_lease,
    write_task_lease,
)
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.registration import (
    RegisterMachineRequest,
    RegistrationRenewRequest,
    RegistrationStore,
    RetireMachineRequest,
)
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import PlacementMode, SubmissionItemInput, SubmissionRequest, TaskPlacement
from qqtools.plugins.qexp.project.task_cell import TaskActiveClaim
from qqtools.plugins.qexp.storage.cas_cell import VersionedCasCell

_RT_A = "a" * 64
_RT_B = "b" * 64
_GEN_A = "0123456789abcdef0123456789abcdef"
_GEN_B = "fedcba9876543210fedcba9876543210"
_BOOT_SAME = "11111111-1111-4111-8111-111111111111"
_BOOT_DIFF = "22222222-2222-4222-8222-222222222222"


def _make_claim(
    *,
    machine_name: str = "gpu-a",
    runtime_id: str = _RT_A,
    reg_gen: str = _GEN_A,
) -> TaskActiveClaim:
    task_id = kernel.TaskId("a2b3c4d5e6f7")
    return TaskActiveClaim(
        attempt_id=kernel.AttemptId(task_id, 1),
        attempt_number=1,
        fencing_token=kernel.FencingToken(1),
        machine_name=kernel.MachineName(machine_name),
        runtime_id=kernel.RuntimeId(runtime_id),
        registration_generation=kernel.Incarnation(reg_gen),
        acquisition_id=kernel.AcquisitionId("acq_f1_1"),
        assigned_gpus=(0,),
        assigned_cpus=1,
        authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
    )


def _setup_store(
    tmp_path: Path, *, now_fn=None, reg_now: datetime | None = None
) -> tuple[ProjectStore, kernel.VerifiedActor, kernel.VerifiedActor]:
    shared = tmp_path / "shared"
    store = storage.DurableStore()
    proj = ProjectStore(
        shared,
        storage=store,
        now_fn=now_fn or (lambda: datetime.now(timezone.utc)),
        require_class_a_for_multiwriter=False,
    )
    layout = proj.layout
    mach = kernel.MachineName("gpu-a")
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
    proj.initialize_project(actor=cli_actor, project_id=kernel.ProjectId("proj-f1"))
    proj.register_machine(
        RegisterMachineRequest(
            machine_name=mach,
            runtime_id=rt,
            shared_root=layout.shared_root,
            host_id=kernel.HostId("host-f1"),
            registration_generation=gen,
            lease_ttl_seconds=3600.0,
            now_utc=reg_now,
        ),
        actor=cli_actor,
    )
    return proj, cli_actor, agent_actor


def _make_obs(obs_id: str, observed_at: datetime, *, boot_id: str = _BOOT_DIFF) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=observed_at,
        monotonic_observed_at=100.0,
        boot_id=kernel.BootId(boot_id),
        lower_error_seconds=-0.05,
        upper_error_seconds=0.05,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.01,
    )


def _submit_task_on_gpu_a(proj: ProjectStore, actor: kernel.VerifiedActor, key: str) -> kernel.TaskId:
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "ok"),
                working_directory=str(proj.layout.shared_root.parent),
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(kernel.MachineName("gpu-a"),)),
            ),
        ),
        idempotency_key=key,
    )
    prepared = proj.prepare_submission(req, actor=actor)
    res = proj.continue_submission(prepared.operation_id, kernel.ExpectedRevision(prepared.prepared_rev), actor=actor)
    assert res.task_ids
    return res.task_ids[0]


def test_c1_live_agent_and_delegated_worker_holder_validation() -> None:
    claim = _make_claim()
    caps = kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE
    direct_ok = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.LIVE_AGENT,
        capabilities=caps,
        machine_name=claim.machine_name,
        runtime_id=claim.runtime_id,
        registration_generation=claim.registration_generation,
    )
    delegated_ok = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        capabilities=caps,
        machine_name=claim.machine_name,
        runtime_id=claim.runtime_id,
        registration_generation=claim.registration_generation,
    )
    delegated_wrong_rt = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        capabilities=caps,
        machine_name=claim.machine_name,
        runtime_id=kernel.RuntimeId(_RT_B),
        registration_generation=claim.registration_generation,
    )
    delegated_wrong_gen = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        capabilities=caps,
        machine_name=claim.machine_name,
        runtime_id=claim.runtime_id,
        registration_generation=kernel.Incarnation(_GEN_B),
    )
    cli_actor = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.CLI,
        capabilities=kernel.PrincipalCapabilities.OBSERVE,
        machine_name=claim.machine_name,
    )
    assert is_live_agent_actor(direct_ok) is True
    assert is_live_agent_actor(delegated_ok) is True
    assert is_live_agent_actor(cli_actor) is False
    assert claim_holder_matches_actor(claim, direct_ok) is True
    assert claim_holder_matches_actor(claim, delegated_ok) is True
    assert claim_holder_matches_actor(claim, delegated_wrong_rt) is False
    assert claim_holder_matches_actor(claim, delegated_wrong_gen) is False


def test_c2_cas_publish_runs_before_link_check_and_fence_inside_lock(tmp_path: Path) -> None:
    cell_dir = tmp_path / "cell"
    staging = storage.StagingArea(tmp_path / "stage", "test", "f1")
    cell = VersionedCasCell(cell_dir, staging, max_bytes=64 * 1024)

    class _AbortPreLink(RuntimeError):
        pass

    events: list[str] = []

    from contextlib import contextmanager

    from qqtools.plugins.qexp.storage import cas_cell as cas_mod

    orig_lock = cas_mod._cell_entry_lock
    orig_fence = cas_mod.check_mutation_fence

    @contextmanager
    def _tracking_lock(stat_res):
        events.append("lock_enter")
        try:
            with orig_lock(stat_res):
                yield
        finally:
            events.append("lock_exit")

    def _tracking_fence(path: Path) -> None:
        events.append("fence_check")
        orig_fence(path)

    def _check() -> None:
        events.append("before_link_check")
        raise _AbortPreLink("lease expired right before os.link")

    with (
        patch.object(cas_mod, "_cell_entry_lock", _tracking_lock),
        patch.object(cas_mod, "check_mutation_fence", _tracking_fence),
    ):
        with pytest.raises(_AbortPreLink):
            cell.cas_publish(
                0,
                {"k": "v1"},
                tx_id="tx-f1-1",
                commit_nonce="0123456789abcdef0123456789abcdef",
                causal_chain_verifier=lambda _rev, _tx, _nonce: True,
                before_link_check=_check,
            )

    lock_enter = events.index("lock_enter")
    lock_exit = events.index("lock_exit")
    assert events.index("before_link_check") > lock_enter
    assert events.index("before_link_check") < lock_exit
    # Final fence check inside the lock occurs immediately before before_link_check.
    assert events[lock_enter + 1 : lock_exit] == ["fence_check", "before_link_check"]
    assert isinstance(cell.read_latest(ensure_durable=False), storage.CellReadEmpty)


def test_c3_authorize_launch_rejects_expired_lease_in_before_link_check(tmp_path: Path) -> None:
    base_now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    clock_box = [base_now]
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: clock_box[0], reg_now=base_now)
    tid = _submit_task_on_gpu_a(proj, cli_actor, "c3-key")

    obs = _make_obs("obs_c3", base_now)
    claim = proj.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx_c3_claim"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c3"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
            lease_ttl_seconds=10.0,
            updated_at=base_now,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None

    orig_cas = VersionedCasCell.cas_publish

    def _stall_and_publish(self, *args, **kwargs):
        cb = kwargs.get("before_link_check")
        # Advance clock past lease expiry right before the final pre-link check runs.
        clock_box[0] = base_now + timedelta(seconds=20)
        if cb is not None:
            cb()
        return orig_cas(self, *args, **kwargs)

    with patch.object(VersionedCasCell, "cas_publish", _stall_and_publish):
        auth = proj.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=tid,
                tx_id=kernel.TxId("tx_c3_auth"),
                attempt_id=claim.active_claim.attempt_id,
                fencing_token=claim.active_claim.fencing_token,
                machine_name=kernel.MachineName("gpu-a"),
                acquisition_id=kernel.AcquisitionId("acq_c3"),
                launch_id=kernel.LaunchId("ln_c3"),
                caller_clock=_make_obs("obs_c3_auth", base_now),
            ),
            actor=agent_actor,
        )
    assert auth.status == "rejected"
    assert auth.reason is not None and auth.reason.code == "lease_expired"


def test_c4_renew_lease_rejects_missing_and_expired_including_backdated(tmp_path: Path) -> None:
    base_now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    clock_box = [base_now]
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: clock_box[0], reg_now=base_now)
    tid = _submit_task_on_gpu_a(proj, cli_actor, "c4-key")
    claim = proj.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx_c4_claim"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c4"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_make_obs("obs_c4", base_now),
            lease_ttl_seconds=10.0,
            updated_at=base_now,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None

    # Advance past expiry: even a backdated renewed_at must be rejected!
    clock_box[0] = base_now + timedelta(seconds=30)
    expired = proj.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=tid,
            attempt_id=claim.active_claim.attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c4"),
            clock_observation=_make_obs("obs_c4_r1", base_now),
            lease_ttl_seconds=30.0,
            renewed_at=base_now,
        ),
        actor=agent_actor,
    )
    assert expired.status == "rejected"
    assert expired.reason is not None and expired.reason.code == "lease_expired"

    # Unlink sidecar: renew must reject with lease_missing rather than recreate seq=1.
    proj.layout.task_lease_file(tid, claim.active_claim.fencing_token).unlink()
    missing = proj.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=tid,
            attempt_id=claim.active_claim.attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c4"),
            clock_observation=_make_obs("obs_c4_r2", clock_box[0]),
            lease_ttl_seconds=30.0,
        ),
        actor=agent_actor,
    )
    assert missing.status == "rejected"
    assert missing.reason is not None and missing.reason.code == "lease_missing"


def test_c5_clock_observation_same_boot_wall_rollback_rejected() -> None:
    now = datetime(2026, 6, 1, 12, 0, 1, tzinfo=timezone.utc)
    obs = kernel.ClockObservation(
        observation_id="obs_rollback_1",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=now - timedelta(seconds=1),
        monotonic_observed_at=100.0,
        boot_id=kernel.BootId(_BOOT_SAME),
        lower_error_seconds=-0.05,
        upper_error_seconds=0.05,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.01,
    )
    policy = kernel.LeasePolicy(max_clock_skew_seconds=1.0, clock_observation_max_age_seconds=30.0)

    reason, bound = _validate_clock_observation_for_lease(
        obs,
        policy,
        now_dt=now,
        now_monotonic=110.0,
        current_boot_id=_BOOT_SAME,
    )
    assert reason is not None and reason.code == "clock_wall_rollback"
    assert bound is None

    reason_reg, bound_reg = _validate_clock_observation_for_lease(
        obs,
        policy,
        now_dt=now,
        now_monotonic=99.0,
        current_boot_id=_BOOT_SAME,
    )
    assert reason_reg is not None and reason_reg.code == "clock_monotonic_regression"
    assert bound_reg is None

    # Synthetic/different boot ID preserves wall-clock-only evaluation for tests.
    reason_synth, bound_synth = _validate_clock_observation_for_lease(
        obs,
        policy,
        now_dt=now,
        now_monotonic=110.0,
        current_boot_id=_BOOT_DIFF,
    )
    assert reason_synth is None
    assert bound_synth is not None

    # Wall clock already stale by 600s reports clock_observation_stale even with mismatched monotonic.
    stale_obs = kernel.ClockObservation(
        observation_id="obs_stale_1",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=now - timedelta(seconds=600),
        monotonic_observed_at=100.0,
        boot_id=kernel.BootId(_BOOT_SAME),
        lower_error_seconds=-0.05,
        upper_error_seconds=0.05,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.01,
    )
    reason_stale, _ = _validate_clock_observation_for_lease(
        stale_obs,
        policy,
        now_dt=now,
        now_monotonic=999999.0,
        current_boot_id=_BOOT_SAME,
    )
    assert reason_stale is not None and reason_stale.code == "clock_observation_stale"


def test_c5_synthetic_same_boot_explicit_now_dt_does_not_trigger_rollback(tmp_path: Path) -> None:
    base_now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    clock_box = [base_now]
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: clock_box[0], reg_now=base_now)
    tid = _submit_task_on_gpu_a(proj, cli_actor, "c5-synth-key")
    os_boot = storage.current_process_scope().boot_id
    # Hardcoded monotonic_observed_at with explicit updated_at must NOT compare against host monotonic clock.
    synth_obs = _make_obs("obs_c5_synth", base_now, boot_id=os_boot)
    claim = proj.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx_c5_synth"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c5_synth"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=synth_obs,
            lease_ttl_seconds=30.0,
            updated_at=base_now,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None


def test_c1_delegated_worker_rejected_by_commit_terminal_and_close_unconsumed(tmp_path: Path) -> None:
    base_now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    clock_box = [base_now]
    proj, cli_actor, agent_actor = _setup_store(tmp_path, now_fn=lambda: clock_box[0], reg_now=base_now)
    tid = _submit_task_on_gpu_a(proj, cli_actor, "c1-enforce-key")

    claim = proj.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx_c1_claim"),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c1"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=base_now,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    auth = proj.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx_c1_auth"),
            attempt_id=claim.active_claim.attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c1"),
            launch_id=kernel.LaunchId("ln_c1"),
        ),
        actor=agent_actor,
    )
    assert auth.status == "authorized"

    caps = kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE
    wrong_rt_delegated = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        capabilities=caps,
        machine_name=kernel.MachineName("gpu-a"),
        runtime_id=kernel.RuntimeId(_RT_B),
        registration_generation=kernel.Incarnation(_GEN_A),
    )
    wrong_gen_delegated = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        capabilities=caps,
        machine_name=kernel.MachineName("gpu-a"),
        runtime_id=kernel.RuntimeId(_RT_A),
        registration_generation=kernel.Incarnation(_GEN_B),
    )

    with pytest.raises(kernel.ConflictError) as exc_term:
        proj.commit_terminal(
            CommitTerminalRequest(
                task_id=tid,
                attempt_id=claim.active_claim.attempt_id,
                fencing_token=claim.active_claim.fencing_token,
                terminal_phase="succeeded",
                tx_id=kernel.TxId("tx_c1_term"),
                exit_code=0,
            ),
            actor=wrong_rt_delegated,
        )
    assert exc_term.value.code == "claim_holder_mismatch"

    close_res = proj.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx_c1_close"),
            attempt_id=claim.active_claim.attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_c1"),
            launch_id=kernel.LaunchId("ln_c1"),
        ),
        actor=wrong_gen_delegated,
    )
    assert close_res.status == "not_active"
    assert close_res.reason is not None and close_res.reason.code == "claim_holder_mismatch"


def test_c6_write_task_lease_allows_orphan_initial_replace_only_for_seq1(tmp_path: Path) -> None:
    layout = ProjectLayout(tmp_path / "shared")
    store = storage.DurableStore()
    locks = ProjectLockManager(layout)
    task_id = kernel.TaskId("b2c3d4e5f6a7")
    token = kernel.FencingToken(1)
    layout.task_dir(task_id).mkdir(parents=True, exist_ok=True)
    schema_lock = Path(locks.schema_key().canonical_path)
    schema_lock.parent.mkdir(parents=True, exist_ok=True)
    schema_lock.touch()

    rec1 = TaskLeaseRecord(
        task_id=task_id,
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=token,
        machine_name=kernel.MachineName("gpu-a"),
        lease_seq=1,
        renewed_at="2026-06-01T12:00:00Z",
        lease_expires_at="2026-06-01T12:02:00Z",
        clock_observation_id="obs_1",
        clock_error_bound_seconds=0.1,
    )
    write_task_lease(layout, storage=store, locks=locks, record=rec1)

    rec1_retry = TaskLeaseRecord(
        task_id=task_id,
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=token,
        machine_name=kernel.MachineName("gpu-b"),
        lease_seq=1,
        renewed_at="2026-06-01T12:00:05Z",
        lease_expires_at="2026-06-01T12:02:05Z",
        clock_observation_id="obs_2",
        clock_error_bound_seconds=0.1,
    )
    with pytest.raises(kernel.ConflictError):
        write_task_lease(layout, storage=store, locks=locks, record=rec1_retry)

    write_task_lease(
        layout,
        storage=store,
        locks=locks,
        record=rec1_retry,
        allow_orphan_initial_replace=True,
    )
    loaded = read_task_lease(layout, storage=store, task_id=task_id, fencing_token=token)
    assert loaded is not None and loaded.machine_name == kernel.MachineName("gpu-b")

    # Advance to seq=2, then prove allow_orphan_initial_replace CANNOT overwrite seq > 1.
    rec2 = TaskLeaseRecord(
        task_id=task_id,
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=token,
        machine_name=kernel.MachineName("gpu-b"),
        lease_seq=2,
        renewed_at="2026-06-01T12:00:10Z",
        lease_expires_at="2026-06-01T12:02:10Z",
        clock_observation_id="obs_3",
        clock_error_bound_seconds=0.1,
    )
    write_task_lease(layout, storage=store, locks=locks, record=rec2)
    with pytest.raises(kernel.ConflictError):
        write_task_lease(
            layout,
            storage=store,
            locks=locks,
            record=rec1_retry,
            allow_orphan_initial_replace=True,
        )


def test_c7_submission_aborts_when_target_retired_before_commit(tmp_path: Path) -> None:
    proj, cli_actor, _agent_actor = _setup_store(tmp_path)
    mach = kernel.MachineName("gpu-a")

    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "hi"),
                working_directory=str(proj.layout.shared_root.parent),
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(mach,)),
            ),
        ),
        idempotency_key="c7-retired-target",
    )
    prepared = proj.prepare_submission(req, actor=cli_actor)
    retire_now = datetime.now(timezone.utc) + timedelta(hours=2)
    proj.retire_machine(
        RetireMachineRequest(
            machine_name=mach,
            expected_generation=kernel.Incarnation(_GEN_A),
            reason="maintenance",
            now_utc=retire_now,
            now_monotonic=100.0,
        ),
        actor=cli_actor,
        reclaimer_clock=_make_obs("obs_ret", retire_now),
    )
    with pytest.raises(kernel.ConflictError) as exc_info:
        proj.continue_submission(
            prepared.operation_id,
            kernel.ExpectedRevision(prepared.prepared_rev),
            actor=cli_actor,
        )
    assert exc_info.value.code == "unregistered_target_machine"


def test_c7_grouped_submission_missing_target_clears_pending(tmp_path: Path) -> None:
    proj, cli_actor, _agent_actor = _setup_store(tmp_path)
    group_name = kernel.GroupName("grp-c7")
    mach_a = kernel.MachineName("gpu-a")
    missing_mach = kernel.MachineName("gpu-missing")
    proj.create_group(group_name, actor=cli_actor)
    proj.update_group_workers(
        GroupWorkerUpdateRequest(
            group_name=group_name,
            worker_updates={
                mach_a.value: {"role": "primary", "gpu_limit_gpus": 1, "state": "active"},
                missing_mach.value: {"role": "primary", "gpu_limit_gpus": 1, "state": "active"},
            },
        ),
        actor=cli_actor,
    )
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "grp"),
                working_directory=str(proj.layout.shared_root.parent),
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(missing_mach,)),
            ),
        ),
        target_group=group_name,
        idempotency_key="c7-grp-missing",
    )
    prepared = proj.prepare_submission(req, actor=cli_actor)
    with pytest.raises(kernel.ConflictError) as exc_info:
        proj.continue_submission(
            prepared.operation_id,
            kernel.ExpectedRevision(prepared.prepared_rev),
            actor=cli_actor,
        )
    assert exc_info.value.code == "unregistered_target_machine"
    grp = GroupCellStore(proj.layout, storage=storage.DurableStore(), locks=proj.locks).read_group(
        group_name, ensure_durable=True
    )
    assert grp is not None and grp.pending_submission is None


def test_c12_launch_handoff_bounds_enforced() -> None:
    assert MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS == 1.0
    assert MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS == 300.0
    with pytest.raises(kernel.ValidationError):
        LaunchHandoffPolicy(handoff_timeout_seconds=0.5)
    with pytest.raises(kernel.ValidationError):
        LaunchHandoffPolicy(handoff_timeout_seconds=301.0)
    with pytest.raises(kernel.ValidationError):
        LaunchHandoffPolicy(handoff_timeout_seconds=10.0, max_handoff_timeout_seconds=301.0)
    ok_policy = LaunchHandoffPolicy(handoff_timeout_seconds=1.0, max_handoff_timeout_seconds=300.0)
    assert ok_policy.handoff_timeout_seconds == 1.0

    task_id = kernel.TaskId("c2d3e4f5a6b7")
    with pytest.raises(kernel.ValidationError):
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx_f1_handoff"),
            attempt_id=kernel.AttemptId(task_id, 1),
            fencing_token=kernel.FencingToken(1),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_f1_h"),
            launch_id=kernel.LaunchId("ln_f1_h"),
            launch_handoff_timeout_seconds=0.5,
        )
    with pytest.raises(kernel.ValidationError):
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx_f1_handoff2"),
            attempt_id=kernel.AttemptId(task_id, 1),
            fencing_token=kernel.FencingToken(1),
            machine_name=kernel.MachineName("gpu-a"),
            acquisition_id=kernel.AcquisitionId("acq_f1_h"),
            launch_id=kernel.LaunchId("ln_f1_h"),
            launch_handoff_timeout_seconds=301.0,
        )


def test_r10_registration_renew_rejects_stale_expected_revision(tmp_path: Path) -> None:
    proj, cli_actor, _agent_actor = _setup_store(tmp_path)
    reg_store = RegistrationStore(proj.layout, storage=storage.DurableStore(), locks=proj.locks)
    mach = kernel.MachineName("gpu-a")
    cur = reg_store.read_machine_registration(mach, ensure_durable=True)
    assert cur is not None

    # Exact current revision succeeds and advances revision.
    ok = proj.validate_and_renew_registration(
        RegistrationRenewRequest(
            machine_name=mach,
            runtime_id=kernel.RuntimeId(_RT_A),
            registration_generation=kernel.Incarnation(_GEN_A),
            expected_revision=kernel.ExpectedRevision(cur.rev),
        ),
        actor=cli_actor,
    )
    assert ok.status == "renewed" and ok.record is not None
    assert ok.record.rev.value == cur.rev.value + 1

    # Stale revision raises ConflictError("registration_cas_lost", ...).
    with pytest.raises(kernel.ConflictError) as exc_info:
        proj.validate_and_renew_registration(
            RegistrationRenewRequest(
                machine_name=mach,
                runtime_id=kernel.RuntimeId(_RT_A),
                registration_generation=kernel.Incarnation(_GEN_A),
                expected_revision=kernel.ExpectedRevision(cur.rev),
            ),
            actor=cli_actor,
        )
    assert exc_info.value.code == "registration_cas_lost"
