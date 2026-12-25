"""Integration tests for N03: lease policy mutation guard vs active claims."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.app.commands.machine_ctl import reset_project_config, set_project_config
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest, ExecutionClaimService
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.gather import GatherStore
from qqtools.plugins.qexp.project.group_cell import GroupCellStore
from qqtools.plugins.qexp.project.layout import ProjectLayout, observation_shard_scope_key
from qqtools.plugins.qexp.project.lease import LeasePolicyStore
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import ObligationStore
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore
from qqtools.plugins.qexp.project.scope_fence import ClearScopeTxRequest, ScopeFenceStore, ScopeTouch
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission_pages import SubmissionPagesStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskControlState,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx

_UTC = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_UTC_ISO = "2026-12-24T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-n03-guard")
_MACHINE = kernel.MachineName("gpu-01")
_TASK_1 = kernel.TaskId("000000000001")
_RUNTIME = kernel.RuntimeId("a" * 64)
_REG_GEN = kernel.Incarnation("reg-gen-0001")
_ACQ_1 = kernel.AcquisitionId("acq-0001")
_BOOT_ID = kernel.BootId("11111111-2222-4333-8444-555555555555")


def _agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME,
        executor_epoch=kernel.Epoch(1),
        registration_generation=_REG_GEN,
    )


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.CLI,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME,
    )


def _clock_obs(obs_id: str = "obs-n03-1") -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=_UTC,
        monotonic_observed_at=10.0,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _build_env(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "shared"
    root.mkdir(parents=True)
    durable = storage.DurableStore()
    locks = ProjectLockManager(root)
    initialize_shared_root(
        root,
        storage=durable,
        project_id=_PROJECT_ID,
        created_at=_UTC,
        locks=locks.hierarchy,
    )
    layout = ProjectLayout(root)
    staging = storage.StagingArea(layout.tmp_dir, "test", "n03")
    pstore = ProjectStore(
        root,
        storage=durable,
        locks=locks,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _UTC,
    )
    scope_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=durable, locks=locks, staging=staging)
    tasks = TaskCellStore(layout, storage=durable, locks=locks, staging=staging)
    groups = GroupCellStore(layout, storage=durable, locks=locks, staging=staging)
    registrations = RegistrationStore(layout, storage=durable, locks=locks, staging=staging)
    obligations = ObligationStore(layout, storage=durable, locks=locks, staging=staging)
    pages = SubmissionPagesStore(layout, storage=durable, locks=locks, staging=staging)
    lease_policies = LeasePolicyStore(layout, storage=durable, locks=locks)
    project_tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        scope_fences=scope_fences,
        require_class_a_for_multiwriter=False,
    )
    gathers = GatherStore(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        task_store=tasks,
        group_store=groups,
        registration_store=registrations,
        scope_fences=scope_fences,
        project_tx=project_tx,
        staging=staging,
    )
    claims = ExecutionClaimService(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        task_store=tasks,
        group_store=groups,
        gather_store=gathers,
        registration_store=registrations,
        obligation_store=obligations,
        scope_fences=scope_fences,
        project_tx=project_tx,
        lease_policy_store=lease_policies,
        submission_pages=pages,
        staging=staging,
        now_fn=lambda: _UTC,
    )
    registrations.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME,
            shared_root=root,
            registration_generation=_REG_GEN,
            host_id=kernel.HostId("host-n03-1"),
            lease_ttl_seconds=3600.0,
            now_utc=_UTC,
        ),
        actor=_cli_actor(),
    )
    # Seed a queued task ready to be claimed.
    agg = TaskAggregate(
        task_id=_TASK_1,
        name=f"task-{_TASK_1.value}",
        created_at=_UTC_ISO,
        updated_at=_UTC_ISO,
        phase="queued",
        phase_changed_at=_UTC_ISO,
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=kernel.Digest("1" * 64),
            inline_spec={"command": ["python", "train.py"]},
        ),
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_MACHINE,)),
        scheduling=TaskSchedulingState(queue_rank=1),
        actor=TaskActor.from_verified(_cli_actor()),
        control=TaskControlState(),
    )
    seed_res = project_tx.run_cell_tx(
        locks=(LockSpec(locks.task_key(_TASK_1), mode="exclusive"),),
        scope_touches=(),
        cell=tasks.cell(_TASK_1),
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId("seed-n03-1"),
        build_payload=lambda _snap: (agg.to_payload(), ()),
        actor=_cli_actor(),
        updated_at=_UTC,
    )
    assert seed_res.outcome == "won"
    return {
        "root": root,
        "layout": layout,
        "storage": durable,
        "locks": locks,
        "pstore": pstore,
        "claims": claims,
        "tasks": tasks,
        "scope_fences": scope_fences,
        "lease_policies": lease_policies,
    }


def _clear_obs_pending(env: dict[str, Any], tx_id: str) -> None:
    locks: ProjectLockManager = env["locks"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    obs_scope = observation_shard_scope_key(_TASK_1)
    with (
        locks.shared(locks.schema_key(), create=False),
        locks.exclusive(locks.scope_key(obs_scope)),
    ):
        snap = scope_fences.read_scope_fence(obs_scope, ensure_durable=True)
        assert snap is not None
        scope_fences.clear_scope_tx(
            ClearScopeTxRequest(
                scope_key=obs_scope,
                expected_rev=kernel.ExpectedRevision(snap.rev),
                tx_id=kernel.TxId(f"clr-{tx_id}"),
                clear_tx_ids=(kernel.TxId(tx_id),),
                updated_at=_UTC_ISO,
            ),
            actor=_agent_actor(),
        )


def _claim_task(
    claims: ExecutionClaimService,
    *,
    authority_mode: kernel.AuthorityMode = kernel.AuthorityMode.HOLDER_BOUND,
    tx_id: str = "claim-n03-1",
) -> Any:
    return claims.commit_claim(
        CommitClaimRequest(
            task_id=_TASK_1,
            machine_name=_MACHINE,
            tx_id=kernel.TxId(tx_id),
            acquisition_id=_ACQ_1,
            assigned_gpus=(0,),
            authority_mode=authority_mode,
            clock_observation=_clock_obs() if authority_mode is kernel.AuthorityMode.BOUNDED_LEASE else None,
            updated_at=_UTC,
        ),
        actor=_agent_actor(),
    )


def test_n03_set_reset_save_rejected_with_active_claim_and_allowed_when_idle(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    locks: ProjectLockManager = env["locks"]
    pstore: ProjectStore = env["pstore"]
    claims: ExecutionClaimService = env["claims"]
    lease_policies: LeasePolicyStore = env["lease_policies"]

    # Queued task (no active claim) -> set and reset succeed.
    res_set = set_project_config(root, "lease", {"ttl_seconds": 300}, machine_name=_MACHINE)
    assert res_set.new_value["ttl_seconds"] == 300
    res_reset = reset_project_config(root, "lease", machine_name=_MACHINE)
    assert res_reset.new_value["ttl_seconds"] == kernel.LeasePolicy().ttl_seconds
    locks.assert_stack_empty()

    # Commit a HOLDER_BOUND claim (previously skipped Rank 69 when Class A disabled!).
    outcome = _claim_task(claims, authority_mode=kernel.AuthorityMode.HOLDER_BOUND)
    assert outcome.status == "committed", outcome.reason
    # Clear the obs pending intent so rejection specifically proves authoritative Task scan.
    _clear_obs_pending(env, "claim-n03-1")
    locks.assert_stack_empty()

    # All mutation paths must reject while active_claim exists.
    with pytest.raises(OperationalError) as set_exc:
        set_project_config(root, "lease", {"ttl_seconds": 600}, machine_name=_MACHINE)
    assert set_exc.value.code == "active_claims_present"

    with pytest.raises(OperationalError) as reset_exc:
        reset_project_config(root, "lease", machine_name=_MACHINE)
    assert reset_exc.value.code == "active_claims_present"

    with pytest.raises(kernel.ConflictError) as save_exc:
        pstore.save_lease_policy(kernel.LeasePolicy(ttl_seconds=600), actor=_cli_actor())
    assert save_exc.value.code == "active_claims_present"

    with pytest.raises(kernel.ConflictError) as direct_exc:
        lease_policies.save_lease_policy(kernel.LeasePolicy(ttl_seconds=600))
    assert direct_exc.value.code == "active_claims_present"

    locks.assert_stack_empty()
    assert pstore.reader.read_lease_policy().ttl_seconds == kernel.LeasePolicy().ttl_seconds


def test_n03_race_claim_wins_during_scan_rejects_policy_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    locks: ProjectLockManager = env["locks"]
    pstore: ProjectStore = env["pstore"]
    claims: ExecutionClaimService = env["claims"]

    scan_finished = threading.Event()
    claim_finished = threading.Event()
    orig_scan = LeasePolicyStore._scan_active_claims_unlocked

    def _paused_scan(self: LeasePolicyStore) -> bool:
        ok = orig_scan(self)
        if not scan_finished.is_set():
            scan_finished.set()
            assert claim_finished.wait(timeout=10), "concurrent claim did not finish"
        return ok

    monkeypatch.setattr(LeasePolicyStore, "_scan_active_claims_unlocked", _paused_scan)

    policy_result: list[Exception | None] = []

    def _update_policy() -> None:
        try:
            set_project_config(root, "lease", {"ttl_seconds": 999}, machine_name=_MACHINE)
            policy_result.append(None)
        except Exception as exc:  # pragma: no cover - asserted below
            policy_result.append(exc)

    t = threading.Thread(target=_update_policy)
    t.start()
    assert scan_finished.wait(timeout=10)

    # HOLDER_BOUND claim with Class A disabled MUST still bump obs:<shard> and commit cleanly.
    outcome = _claim_task(claims, authority_mode=kernel.AuthorityMode.HOLDER_BOUND, tx_id="claim-race-1")
    assert outcome.status == "committed", outcome.reason
    claim_finished.set()

    t.join(timeout=10)
    assert not t.is_alive()
    assert len(policy_result) == 1
    assert isinstance(policy_result[0], OperationalError)
    assert policy_result[0].code in {"active_claims_present", "active_claims_or_pending_intents"}
    assert pstore.reader.read_lease_policy().ttl_seconds == kernel.LeasePolicy().ttl_seconds
    locks.assert_stack_empty()


def test_n03_race_policy_update_wins_first_claim_reads_new_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _build_env(tmp_path)
    locks: ProjectLockManager = env["locks"]
    pstore: ProjectStore = env["pstore"]
    claims: ExecutionClaimService = env["claims"]

    new_ttl = 480
    entered_updater = threading.Event()
    release_updater = threading.Event()
    claim_attempting_config_lock = threading.Event()
    claim_acquired_config_lock = threading.Event()
    claim_outcomes: list[Any] = []
    config_lock_path = locks.project_config_key().canonical_path
    orig_acquire_specs = ProjectLockManager.acquire_specs

    @contextmanager
    def _instrumented_acquire_specs(self: ProjectLockManager, specs: Any) -> Any:
        specs_tuple = tuple(specs)
        is_shared_config = any(
            spec.key.canonical_path == config_lock_path and spec.mode == "shared" for spec in specs_tuple
        )
        if is_shared_config and entered_updater.is_set() and not claim_attempting_config_lock.is_set():
            claim_attempting_config_lock.set()
        with orig_acquire_specs(self, specs_tuple) as acqs:
            if is_shared_config and claim_attempting_config_lock.is_set():
                claim_acquired_config_lock.set()
            yield acqs

    monkeypatch.setattr(ProjectLockManager, "acquire_specs", _instrumented_acquire_specs)

    def _update_policy() -> None:
        def _updater(cur: kernel.LeasePolicy) -> kernel.LeasePolicy:
            entered_updater.set()
            assert release_updater.wait(timeout=10)
            return kernel.LeasePolicy(
                ttl_seconds=new_ttl,
                renew_interval_seconds=cur.renew_interval_seconds,
                max_clock_skew_seconds=cur.max_clock_skew_seconds,
                clock_observation_max_age_seconds=cur.clock_observation_max_age_seconds,
                clock_provider_margin_seconds=cur.clock_provider_margin_seconds,
                renewal_commit_margin_seconds=cur.renewal_commit_margin_seconds,
                retry_initial_seconds=cur.retry_initial_seconds,
                retry_max_seconds=cur.retry_max_seconds,
                retry_jitter_ratio=cur.retry_jitter_ratio,
                lease_loss_action=cur.lease_loss_action,
                clock_provider_priority=cur.clock_provider_priority,
            )

        pstore.update_lease_policy(_updater, actor=_cli_actor())

    def _run_claim() -> None:
        claim_outcomes.append(
            _claim_task(claims, authority_mode=kernel.AuthorityMode.BOUNDED_LEASE, tx_id="claim-race-2")
        )

    t_pol = threading.Thread(target=_update_policy)
    t_pol.start()
    assert entered_updater.wait(timeout=10)

    t_claim = threading.Thread(target=_run_claim)
    t_claim.start()
    assert claim_attempting_config_lock.wait(timeout=10)
    assert not claim_acquired_config_lock.is_set(), "claimant bypassed PROJECT_CONFIG(69, EX)"
    release_updater.set()

    t_pol.join(timeout=10)
    t_claim.join(timeout=10)
    assert claim_acquired_config_lock.is_set()
    assert len(claim_outcomes) == 1
    outcome = claim_outcomes[0]
    assert outcome.status == "committed", outcome.reason
    assert outcome.lease is not None
    expected_exp = kernel.format_utc_seconds(_UTC + timedelta(seconds=new_ttl))
    assert outcome.lease.lease_expires_at == expected_exp
    locks.assert_stack_empty()


def test_n03_unresolved_obs_pending_intent_fails_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    locks: ProjectLockManager = env["locks"]
    scope_fences: ScopeFenceStore = env["scope_fences"]

    obs_scope = observation_shard_scope_key(_TASK_1)
    with (
        locks.shared(locks.schema_key(), create=False),
        locks.exclusive(locks.scope_key(obs_scope)),
    ):
        scope_fences.mark_pending_pre_write(
            ScopeTouch(
                scope_key=obs_scope,
                entity_kind="task",
                subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                subject_id=_TASK_1.value,
                min_source_rev=2,
                op_kind="commit_claim",
            ),
            tx_id=kernel.TxId("stuck-pending-claim"),
            updated_at=_UTC_ISO,
            actor=_agent_actor(),
        )

    with pytest.raises(OperationalError) as exc_info:
        set_project_config(root, "lease", {"ttl_seconds": 360}, machine_name=_MACHINE)
    assert exc_info.value.code == "active_claims_or_pending_intents"
    locks.assert_stack_empty()


def test_n03_corrupt_task_head_fails_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    layout: ProjectLayout = env["layout"]
    locks: ProjectLockManager = env["locks"]

    task_dir = layout.task_dir(_TASK_1)
    json_files = sorted(task_dir.rglob("*.json"))
    assert json_files
    for jf in json_files:
        jf.write_text("{corrupt", encoding="utf-8")

    with pytest.raises(OperationalError) as exc_info:
        set_project_config(root, "lease", {"ttl_seconds": 360}, machine_name=_MACHINE)
    assert exc_info.value.code == "task_cell_indeterminate"
    locks.assert_stack_empty()


def test_n03_missing_tasks_dir_fails_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    layout: ProjectLayout = env["layout"]
    locks: ProjectLockManager = env["locks"]

    import shutil

    shutil.rmtree(layout.tasks_dir)

    with pytest.raises(OperationalError) as exc_info:
        set_project_config(root, "lease", {"ttl_seconds": 360}, machine_name=_MACHINE)
    assert exc_info.value.code == "tasks_dir_missing"
    locks.assert_stack_empty()


def test_n03_missing_task_head_without_tombstone_fails_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    layout: ProjectLayout = env["layout"]
    locks: ProjectLockManager = env["locks"]

    orphan_dir = layout.tasks_dir / "000000000099"
    orphan_dir.mkdir()

    with pytest.raises(OperationalError) as exc_info:
        set_project_config(root, "lease", {"ttl_seconds": 360}, machine_name=_MACHINE)
    assert exc_info.value.code == "task_head_missing"
    locks.assert_stack_empty()


def test_n03_missing_task_head_with_corrupt_tombstone_fails_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    layout: ProjectLayout = env["layout"]
    locks: ProjectLockManager = env["locks"]

    orphan_id = kernel.TaskId("000000000097")
    (layout.tasks_dir / orphan_id.value).mkdir()
    tombstone_path = layout.tombstone_file(orphan_id)
    tombstone_path.parent.mkdir(parents=True, exist_ok=True)
    tombstone_path.write_text("{corrupt", encoding="utf-8")

    with pytest.raises(OperationalError) as exc_info:
        set_project_config(root, "lease", {"ttl_seconds": 360}, machine_name=_MACHINE)
    assert exc_info.value.code == "project_config_error"
    locks.assert_stack_empty()


def test_n03_missing_task_head_with_mismatched_tombstone_fails_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    layout: ProjectLayout = env["layout"]
    locks: ProjectLockManager = env["locks"]
    tasks: TaskCellStore = env["tasks"]

    orphan_id = kernel.TaskId("000000000096")
    other_id = kernel.TaskId("000000000095")
    (layout.tasks_dir / orphan_id.value).mkdir()
    from qqtools.plugins.qexp.project.task_cell import TaskTombstone

    valid_other = TaskTombstone(
        task_id=other_id,
        cleanup_obligation_id=kernel.OperationId("clean-other"),
        cleaned_at=_UTC_ISO,
        cleaned_by_machine=_MACHINE,
        final_task_rev=kernel.Revision(1),
        required_machines=(_MACHINE,),
        last_attempt_number=0,
        fencing_epoch=0,
    )
    tombstone_path = layout.tombstone_file(orphan_id)
    tombstone_path.parent.mkdir(parents=True, exist_ok=True)
    env["storage"].atomic_replace_json(tombstone_path, valid_other.to_dict())
    assert tasks.has_tombstone(orphan_id)

    with pytest.raises(OperationalError) as exc_info:
        set_project_config(root, "lease", {"ttl_seconds": 360}, machine_name=_MACHINE)
    assert exc_info.value.code == "corrupt_tombstone"
    locks.assert_stack_empty()


def test_n03_symlink_in_tasks_dir_fails_closed(tmp_path: Path) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    layout: ProjectLayout = env["layout"]
    locks: ProjectLockManager = env["locks"]

    outside = tmp_path / "outside"
    outside.mkdir()
    (layout.tasks_dir / "000000000098").symlink_to(outside)

    with pytest.raises(OperationalError, match="symlink rejected") as exc_info:
        set_project_config(root, "lease", {"ttl_seconds": 360}, machine_name=_MACHINE)
    assert exc_info.value.code == "project_config_error"
    locks.assert_stack_empty()


def test_n03_bootstrap_toctou_falls_into_guarded_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _build_env(tmp_path)
    root: Path = env["root"]
    locks: ProjectLockManager = env["locks"]
    pstore: ProjectStore = env["pstore"]
    claims: ExecutionClaimService = env["claims"]
    lease_policies: LeasePolicyStore = env["lease_policies"]

    # Commit an active claim so the guarded path MUST reject once initialization is observed.
    toctou_outcome = _claim_task(claims, authority_mode=kernel.AuthorityMode.HOLDER_BOUND, tx_id="claim-toctou")
    assert toctou_outcome.status == "committed", toctou_outcome.reason
    _clear_obs_pending(env, "claim-toctou")
    # Simulate _is_initialized() returning False before lock acquisition, then True inside the lock.
    calls = 0

    def _flipping_is_initialized(self: LeasePolicyStore) -> bool:
        nonlocal calls
        calls += 1
        return calls >= 2

    monkeypatch.setattr(LeasePolicyStore, "_is_initialized", _flipping_is_initialized)

    with pytest.raises(kernel.ConflictError) as exc_info:
        lease_policies.save_lease_policy(kernel.LeasePolicy(ttl_seconds=777))
    assert exc_info.value.code == "active_claims_present"
    assert calls >= 3
    assert pstore.reader.read_lease_policy().ttl_seconds == kernel.LeasePolicy().ttl_seconds
    assert root.exists()
    locks.assert_stack_empty()
