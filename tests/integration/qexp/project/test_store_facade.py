"""Integration tests for the L1 ``project`` public facades (G1-P20)."""

from __future__ import annotations

import ast
import os
import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CleanupAckRequest,
    CleanupPrepareRequest,
    CommitClaimRequest,
    CommitTerminalRequest,
    CommitTerminationRequest,
    DomainEvent,
    FinalizeTaskCleanupStepRequest,
    GroupCancelStepRequest,
    LaunchHandoffPolicy,
    ProgressPolicy,
    ProjectStore,
    ProjectTruthReader,
    ReconcileTxRequest,
    RegisterMachineRequest,
    RenewLeaseRequest,
    SubmissionItemInput,
    SubmissionRequest,
    SyncRunningRequest,
    TaskUpsertedEvent,
)

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_MACHINE = kernel.MachineName("gpu-01")
_RUNTIME = kernel.RuntimeId("a" * 64)
_HOST = kernel.HostId("host-facade-01")
_BOOT = kernel.BootId("11111111-2222-3333-4444-555555555555")
_GROUP = kernel.GroupName("exp-facade")
_REG_GEN = kernel.Incarnation("c" * 32)
_EPOCH = kernel.Epoch(1)


def _actor(
    principal: kernel.PrincipalKind,
    *,
    caps: kernel.PrincipalCapabilities | None = None,
    machine: kernel.MachineName = _MACHINE,
    runtime_id: kernel.RuntimeId | None = _RUNTIME,
    registration_generation: kernel.Incarnation | None = _REG_GEN,
    executor_epoch: kernel.Epoch | None = _EPOCH,
) -> kernel.VerifiedActor:
    ceiling = kernel.PRINCIPAL_CAPABILITY_CEILINGS[principal]
    granted = ceiling if caps is None else caps
    needs_claim_meta = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in granted
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=machine,
        capabilities=granted,
        runtime_id=runtime_id,
        executor_epoch=executor_epoch if needs_claim_meta else None,
        registration_generation=registration_generation if needs_claim_meta else None,
    )


def _worker_actor(
    delegated_from: kernel.PrincipalKind,
    *,
    extra_drop: kernel.PrincipalCapabilities = kernel.PrincipalCapabilities(0),
) -> kernel.VerifiedActor:
    worker_ceiling = kernel.PRINCIPAL_CAPABILITY_CEILINGS[kernel.PrincipalKind.WORKER]
    delegated_ceiling = kernel.PRINCIPAL_CAPABILITY_CEILINGS[delegated_from]
    effective = (worker_ceiling & delegated_ceiling) & ~extra_drop
    needs_claim_meta = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in effective
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.WORKER,
        machine_name=_MACHINE,
        capabilities=effective,
        delegator=delegated_from,
        runtime_id=_RUNTIME,
        executor_epoch=_EPOCH if needs_claim_meta else None,
        registration_generation=_REG_GEN if needs_claim_meta else None,
    )


def _clock(now: datetime = _T0) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=f"obs-{secrets.token_hex(4)}",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=now,
        monotonic_observed_at=time.monotonic(),
        boot_id=_BOOT,
        lower_error_seconds=-0.005,
        upper_error_seconds=0.005,
        max_drift_rate=0.0005,
        provider_margin_seconds=0.002,
    )


def _budget(*, items_limit: int = 64) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=256,
            bytes_limit=1024 * 1024,
            soft_deadline_ms=5000,
        ),
        clock_ns=time.monotonic_ns,
    )


def _digest(seed: str = "a") -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"seed": seed}))


class _RecordingSink:
    def __init__(self, locks: project.ProjectLockManager | None = None) -> None:
        self.events: list[DomainEvent] = []
        self.locks_held_during_callback: list[int] = []
        self._locks = locks

    def attach(self, locks: project.ProjectLockManager) -> None:
        self._locks = locks

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        if self._locks is not None:
            self.locks_held_during_callback.append(len(self._locks.held_locks()))
        self.events.extend(events)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int]]:
    snap: dict[str, tuple[int, int, int]] = {}
    if not root.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            st = os.lstat(full)
            rel = os.path.relpath(full, root)
            snap[rel] = (st.st_size, st.st_ino, st.st_mtime_ns)
    return snap


def _new_store(
    tmp_path: Path,
    *,
    name: str = "shared",
    require_class_a: bool = False,
) -> tuple[Path, storage.DurableStore, ProjectStore, _RecordingSink]:
    root = tmp_path / name
    durable = storage.DurableStore()
    sink = _RecordingSink()
    store = ProjectStore(
        root,
        storage=durable,
        projection_sink=sink,
        require_class_a_for_multiwriter=require_class_a,
        now_fn=lambda: _T0,
    )
    sink.attach(store.locks)
    return root, durable, store, sink


def _bootstrap_with_task(
    tmp_path: Path,
    *,
    env: dict[str, str] | None = None,
) -> tuple[Path, storage.DurableStore, ProjectStore, _RecordingSink, kernel.TaskId, kernel.OperationId]:
    root, durable, store, sink = _new_store(tmp_path)
    cli = _actor(kernel.PrincipalKind.CLI)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)

    identity = store.initialize_project(actor=cli, updated_at=_T0)
    assert identity.format == 7
    assert Path(identity.canonical_shared_root) == root

    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME,
            shared_root=root,
            host_id=_HOST,
            registration_generation=_REG_GEN,
            now_utc=_T0,
        ),
        actor=agent,
    )

    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("python", "train.py"),
                working_directory="/work",
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                name="facade-task",
                env=env if env is not None else {"FOO": "bar"},
            ),
        ),
        target_group=_GROUP,
        create_group=True,
        worker_delta={_MACHINE.value: {"scheduling_role": "primary"}},
        idempotency_key="idem-facade-001",
    )
    prepared = store.prepare_submission(req, actor=cli, updated_at=_T0)
    result = store.continue_submission(
        prepared.operation_id,
        kernel.ExpectedRevision(prepared.prepared_rev),
        actor=cli,
        updated_at=_T0,
    )
    assert len(result.task_ids) == 1
    return root, durable, store, sink, result.task_ids[0], prepared.operation_id


def test_initialize_project_rejects_symlink_root_aa03(tmp_path: Path) -> None:
    real_dir = tmp_path / "real-shared"
    real_dir.mkdir()
    link_dir = tmp_path / "link-shared"
    link_dir.symlink_to(real_dir)

    _, _, store, _ = _new_store(tmp_path, name="link-shared")
    cli = _actor(kernel.PrincipalKind.CLI)
    with pytest.raises(storage.SymlinkRejectedError):
        store.initialize_project(actor=cli, updated_at=_T0)


def test_end_to_end_lifecycle_through_store_facade(tmp_path: Path) -> None:
    root, durable, store, sink, task_id, op_id = _bootstrap_with_task(tmp_path)
    agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    worker_no_sig = _worker_actor(
        kernel.PrincipalKind.LIVE_AGENT,
        extra_drop=kernel.PrincipalCapabilities.SEND_SIGNAL,
    )
    runner = _actor(kernel.PrincipalKind.RUNNER)
    cli = _actor(kernel.PrincipalKind.CLI)

    # Validate contract & policy saves through ProjectStore.
    schema = store.validate_project_contract(check_multiwriter_qualification=False)
    assert schema.format == 7
    handoff = store.read_launch_handoff_policy()
    saved_handoff = store.save_launch_handoff_policy(
        LaunchHandoffPolicy(
            handoff_timeout_seconds=handoff.handoff_timeout_seconds,
            max_handoff_timeout_seconds=handoff.max_handoff_timeout_seconds,
            updated_at="2026-12-21T12:00:00Z",
        ),
        actor=cli,
    )
    assert saved_handoff.handoff_timeout_seconds == handoff.handoff_timeout_seconds
    prog = store.read_progress_policy()
    store.save_progress_policy(
        ProgressPolicy(live_progress_mode=prog.live_progress_mode, updated_at="2026-12-21T12:00:00Z"),
        actor=cli,
    )
    # N03: submission left an unresolved obs pending intent, so lease policy save fails closed.
    with pytest.raises(kernel.ConflictError) as lease_exc:
        store.save_lease_policy(store.reader.read_lease_policy(), actor=cli)
    assert lease_exc.value.code == "active_claims_or_pending_intents"

    # Read identity & submission via reader.
    identity = store.reader.read_project_identity()
    manifest = store.reader.read_submission_manifest(op_id)
    assert manifest is not None
    assert manifest.state == "COMMITTED"
    reg = store.reader.read_machine_registration(_MACHINE)
    assert reg is not None

    # 1) commit_claim
    acq_id = kernel.AcquisitionId(f"acq-{secrets.token_hex(4)}")
    claim_tx = kernel.TxId("tx-claim-001")
    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=claim_tx,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim_out.status in {"committed", "won"}
    task_after_claim = store.reader.read_task(task_id)
    assert task_after_claim is not None
    assert task_after_claim.active_claim is not None
    assert task_after_claim.current_attempt is not None
    attempt_id = task_after_claim.current_attempt.attempt_id
    token = task_after_claim.active_claim.fencing_token
    rev_after_claim = task_after_claim.rev

    # 2) renew_attempt_lease -> ZERO Task rev bump!
    renew_out = store.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=token,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            clock_observation=_clock(_T0),
            lease_ttl_seconds=60.0,
            renewed_at=_T0,
        ),
        actor=agent,
    )
    assert renew_out.status == "renewed"
    task_after_renew = store.reader.read_task(task_id)
    assert task_after_renew is not None
    assert task_after_renew.rev == rev_after_claim
    lease_rec = store.reader.read_task_lease(task_id, token)
    assert lease_rec is not None
    assert lease_rec.lease_seq >= 1

    # 3) authorize_launch
    launch_id = kernel.LaunchId(f"lch-{secrets.token_hex(4)}")
    auth_out = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-auth-001"),
            attempt_id=attempt_id,
            fencing_token=token,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            launch_id=launch_id,
            caller_clock=_clock(_T0),
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert auth_out.status == "authorized", f"authorize_launch failed: {auth_out.reason}"

    # 4) consume_launch (RUNNER actor)
    claimant = kernel.LaunchClaimant(
        runtime_id=_RUNTIME,
        project_id=identity.project_id,
        binding_gen=reg.registration_generation,
        acquisition_id=acq_id,
        attempt_id=attempt_id,
        fencing_token=token,
        launch_id=launch_id,
        runner_nonce=kernel.Nonce(secrets.token_hex(16)),
        host_id=_HOST,
        boot_id=_BOOT,
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=98765,
    )
    consume_out = store.consume_launch(claimant, actor=runner, updated_at=_T0 + timedelta(seconds=13))
    assert consume_out.status is kernel.ConsumeLaunchStatus.FIRST_GRANTED

    # 5) sync_running_attempt
    proc_id = kernel.ProcessIdentity(
        host_id=_HOST,
        boot_id=claimant.boot_id,
        pid_ns=claimant.pid_ns,
        wrapper_pid=claimant.wrapper_pid,
        wrapper_start_ticks=claimant.wrapper_start_ticks,
        process_group_id=12346,
        process_group_start_ticks=98770,
    )
    sync_out = store.sync_running_attempt(
        SyncRunningRequest(
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=token,
            process_identity=proc_id,
            launch_claimant=claimant,
            running_at=_T0 + timedelta(seconds=14),
        ),
        actor=agent,
    )
    assert sync_out.status == "committed"

    # 6) commit_termination_signal with WORKER(LIVE_AGENT) lacking SEND_SIGNAL!
    assert kernel.PrincipalCapabilities.SEND_SIGNAL not in worker_no_sig.capabilities
    term_sig_out = store.commit_termination_signal(
        CommitTerminationRequest(
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=token,
            decision_id="term-dec-001",
            signal_digest=_digest("sig"),
            process_identity=proc_id,
            recorded_at=_T0 + timedelta(seconds=15),
            signal=15,
        ),
        actor=worker_no_sig,
    )
    assert term_sig_out.status == "committed"

    # 7) commit_terminal
    term_out = store.commit_terminal(
        CommitTerminalRequest(
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=token,
            terminal_phase="succeeded",
            completed_at=_T0 + timedelta(seconds=20),
            exit_code=0,
            process_identity=proc_id,
        ),
        actor=agent,
    )
    assert term_out.status == "committed"

    # 8) prepare_task_cleanup -> record_cleanup_ack (AD-02) -> finalize_task_cleanup_step
    prepared_cleanup = store.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=task_id,
            participating_machines=(_MACHINE,),
            expected_attempt_ids_by_machine={_MACHINE.value: frozenset({attempt_id})},
            due_at=_T0 + timedelta(seconds=25),
        ),
        actor=cli,
    )
    assert prepared_cleanup.required_machines == (_MACHINE,)

    # Reject empty/weak receipt under AD-02.
    with pytest.raises(kernel.QexpError):
        store.record_cleanup_ack(
            CleanupAckRequest(
                obligation_id=prepared_cleanup.obligation_id,
                task_id=task_id,
                machine_name=_MACHINE,
                proof_kind="none_present",  # type: ignore[arg-type]
                receipt_id="",
                receipt_digest=_digest("bad"),
                verified_attempt_ids=frozenset(),
                acknowledged_at="2026-12-21T12:00:30Z",
            ),
            actor=agent,
        )

    ack_out = store.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prepared_cleanup.obligation_id,
            task_id=task_id,
            machine_name=_MACHINE,
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-facade-001",
            receipt_digest=_digest("rcpt-001"),
            verified_attempt_ids=frozenset({attempt_id}),
            acknowledged_at="2026-12-21T12:00:30Z",
        ),
        actor=agent,
    )
    assert ack_out.status == "recorded"
    assert ack_out.all_required_acknowledged is True

    fin_out = store.finalize_task_cleanup_step(
        FinalizeTaskCleanupStepRequest(
            obligation_id=prepared_cleanup.obligation_id,
            task_id=task_id,
            cleaned_at=_T0 + timedelta(seconds=35),
        ),
        budget=_budget(items_limit=64),
        actor=agent,
    )
    assert fin_out.status == "completed"

    # 9) tombstone present AND resolve_or_seal_tx returns TASK_CLEANED!
    tombstone = store.reader.read_task_tombstone(task_id)
    assert tombstone is not None
    assert tombstone.task_id == task_id

    res = store.resolve_or_seal_tx(
        ReconcileTxRequest(
            task_id=task_id,
            tx_id=claim_tx,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            mode="execution_reconcile",
        ),
        actor=agent,
    )
    assert res.decision is kernel.TxDecisionStatus.TASK_CLEANED

    # ProjectionSink callbacks ran strictly with empty lock stack.
    assert sink.locks_held_during_callback
    assert all(count == 0 for count in sink.locks_held_during_callback)
    assert any(isinstance(ev, TaskUpsertedEvent) and ev.entered_terminal for ev in sink.events)
    assert root.exists()
    assert durable is not None


def test_truth_reader_under_read_only_guard_zero_writes_zero_locks(tmp_path: Path) -> None:
    root, durable, store, _, task_id, op_id = _bootstrap_with_task(
        tmp_path,
        env={"MODEL_NAME": "resnet50", "SEED": "42"},
    )
    reader: ProjectTruthReader = store.reader
    assert reader.shared_root == root
    assert reader.layout.shared_root == root

    # Capture a real blob ref & page ref & scope keys to exercise every reader method.
    blob_payload = {"sample": "value"}
    with store.locks.shared(store.locks.schema_key(), create=False):
        put_ref = kernel.Digest(storage.canonical_json_digest(blob_payload))
        durable.create_if_absent_json(store.layout.blob_file(put_ref), blob_payload, max_bytes=1024)
    dep_snap = reader.read_dependency_graph()
    outbox = reader.read_obligation_outbox()
    before = _snapshot_tree(root)
    scope_key = kernel.ScopeKey(f"ready:group.{_GROUP.value}")

    with storage.read_only_guard():
        assert reader.read_project_schema().format == 7
        assert reader.read_project_identity().format == 7
        assert reader.read_mount_qualification() is None
        assert reader.read_lease_policy() is not None
        assert reader.read_launch_handoff_policy() is not None
        assert reader.read_progress_policy() is not None

        catalog = reader.read_scope_catalog()
        assert catalog.scope_key == kernel.ScopeKey("ready:catalog")
        assert catalog.rev.value >= 1
        reader.read_scope_fence(scope_key)
        reader.read_scope_vector((scope_key, kernel.ScopeKey("ready:catalog")))

        task = reader.read_task(task_id)
        assert task is not None
        assert reader.read_task_tombstone(task_id) is None
        assert reader.read_task_lease(task_id, kernel.FencingToken(1)) is None
        env_spec = reader.read_task_env(task_id)
        assert env_spec is not None
        assert dict(env_spec.explicit_env) == {"MODEL_NAME": "resnet50", "SEED": "42"}
        assert reader.read_task_decision(task_id, kernel.TxId("tx-nonexistent")) is None
        with pytest.raises((FileNotFoundError, kernel.QexpError, storage.StorageError)):
            reader.read_detached_attempts_page(task_id, "detached/p000000.missing.json")
        assert reader.read_release_due(task_id, "rel-nonexistent") is None

        grp = reader.read_group(_GROUP)
        assert grp is not None
        with pytest.raises((FileNotFoundError, kernel.QexpError, storage.StorageError)):
            reader.read_group_interval_page(_GROUP, "intervals/p000000.missing.json")

        manifest = reader.read_submission_manifest(op_id)
        assert manifest is not None
        page = reader.read_submission_page(op_id, 0)
        assert len(page.items) == 1

        assert reader.read_dependency_graph().graph_rev == dep_snap.graph_rev
        with pytest.raises((FileNotFoundError, kernel.QexpError, storage.StorageError)):
            reader.read_dependency_tx("tx/0000000001.missing.json")
        with pytest.raises((FileNotFoundError, kernel.QexpError, storage.StorageError)):
            reader.read_dependency_edge_page("pages/s00.r1.missing.json")

        assert reader.read_gather_slot(_MACHINE).phase == "IDLE"
        assert reader.read_rank_authority() is not None

        assert reader.read_obligation_item(kernel.OperationId("obl-missing")) is None
        assert reader.read_obligation_outbox().active_slot_count == outbox.active_slot_count
        with pytest.raises((FileNotFoundError, kernel.QexpError, storage.StorageError)):
            reader.read_obligation_outbox_page("pages/p000000.missing.json")

        assert reader.read_machine_record(_MACHINE) is not None
        assert reader.read_machine_registration(_MACHINE) is not None
        assert reader.read_machine_state(_MACHINE, "agent") is None
        assert reader.read_blob(f"blobs/{put_ref.value}.json", expected_digest=put_ref) == blob_payload

    after = _snapshot_tree(root)
    assert after == before


def test_capability_matrix_negative_and_positive(tmp_path: Path) -> None:
    root, _, store, _, task_id, _ = _bootstrap_with_task(tmp_path)
    runner = _actor(kernel.PrincipalKind.RUNNER)
    cli_drain = _actor(kernel.PrincipalKind.CLI_DRAIN)
    worker_cli_drain = _worker_actor(kernel.PrincipalKind.CLI_DRAIN)
    worker_live_no_sig = _worker_actor(
        kernel.PrincipalKind.LIVE_AGENT,
        extra_drop=kernel.PrincipalCapabilities.SEND_SIGNAL,
    )
    live_agent = _actor(kernel.PrincipalKind.LIVE_AGENT)
    cli = _actor(kernel.PrincipalKind.CLI)

    sub_req = SubmissionRequest(
        items=(SubmissionItemInput(command=("echo", "hi"), working_directory="/work"),),
    )
    claim_req = CommitClaimRequest(
        task_id=task_id,
        tx_id=kernel.TxId("tx-cap-claim"),
        machine_name=_MACHINE,
        acquisition_id=kernel.AcquisitionId("acq-cap-1"),
        assigned_gpus=(0,),
        clock_observation=_clock(_T0),
        updated_at=_T0,
    )
    renew_req = RenewLeaseRequest(
        task_id=task_id,
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=kernel.AcquisitionId("acq-cap-1"),
        clock_observation=_clock(_T0),
        renewed_at=_T0,
    )
    auth_req = AuthorizeLaunchRequest(
        task_id=task_id,
        tx_id=kernel.TxId("tx-cap-auth"),
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=kernel.AcquisitionId("acq-cap-1"),
        launch_id=kernel.LaunchId("lch-cap-1"),
        caller_clock=_clock(_T0),
        updated_at=_T0,
    )
    reg_req = RegisterMachineRequest(
        machine_name=kernel.MachineName("gpu-02"),
        runtime_id=kernel.RuntimeId("b" * 64),
        shared_root=root,
        host_id=kernel.HostId("host-cap-02"),
        now_utc=_T0,
    )

    # RUNNER denied everything except consume_launch.
    for call in (
        lambda: store.initialize_project(actor=runner, updated_at=_T0),
        lambda: store.save_lease_policy(store.reader.read_lease_policy(), actor=runner),
        lambda: store.save_launch_handoff_policy(store.read_launch_handoff_policy(), actor=runner),
        lambda: store.save_progress_policy(store.read_progress_policy(), actor=runner),
        lambda: store.register_machine(reg_req, actor=runner),
        lambda: store.prepare_submission(sub_req, actor=runner, updated_at=_T0),
        lambda: store.commit_claim(claim_req, actor=runner),
        lambda: store.renew_attempt_lease(renew_req, actor=runner),
        lambda: store.authorize_launch(auth_req, actor=runner),
        lambda: store.move_tasks((task_id,), position="front", actor=runner),
        lambda: store.pause_group(_GROUP, actor=runner),
        lambda: store.repair_rank_authority(actor=runner),
        lambda: store.advance_group_cancel_step(
            GroupCancelStepRequest(group_name=_GROUP, obligation_id=kernel.OperationId("obl-gc-1")),
            budget=_budget(items_limit=8),
            actor=runner,
        ),
        lambda: store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=kernel.TxId("tx-runner-rec"),
                subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                mode="execution_reconcile",
            ),
            actor=runner,
        ),
    ):
        with pytest.raises(kernel.CapabilityDeniedError):
            call()

    # CLI_DRAIN & WORKER(CLI_DRAIN) denied claim/renew/authorize/close_unconsumed/submit/queue-control/cancel_task.
    from qqtools.plugins.qexp.project import (
        CloseUnconsumedLaunchRequest,
        CommitHistoricalTerminalRequest,
        CommitTerminalRequest,
        ExpirePrelaunchRequest,
    )

    close_req = CloseUnconsumedLaunchRequest(
        task_id=task_id,
        tx_id=kernel.TxId("tx-cap-close"),
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=kernel.FencingToken(1),
        machine_name=_MACHINE,
        acquisition_id=kernel.AcquisitionId("acq-cap-1"),
        launch_id=kernel.LaunchId("lch-cap-1"),
    )
    expire_req = ExpirePrelaunchRequest(
        task_id=task_id,
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=kernel.FencingToken(1),
        tx_id=kernel.TxId("tx-cap-expire"),
    )
    term_req = CommitTerminalRequest(
        task_id=task_id,
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=kernel.FencingToken(1),
        terminal_phase="failed",
        tx_id=kernel.TxId("tx-cap-term"),
    )
    hist_req = CommitHistoricalTerminalRequest(
        task_id=task_id,
        attempt_id=kernel.AttemptId(task_id, 1),
        fencing_token=kernel.FencingToken(1),
        terminal_phase="failed",
        tx_id=kernel.TxId("tx-cap-hist"),
    )
    for drained in (cli_drain, worker_cli_drain):
        for call in (
            lambda d=drained: store.prepare_submission(sub_req, actor=d, updated_at=_T0),
            lambda d=drained: store.commit_claim(claim_req, actor=d),
            lambda d=drained: store.renew_attempt_lease(renew_req, actor=d),
            lambda d=drained: store.authorize_launch(auth_req, actor=d),
            lambda d=drained: store.cancel_task(task_id, terminate_running=False, actor=d),
            lambda d=drained: store.move_tasks((task_id,), position="front", actor=d),
            lambda d=drained: store.pause_group(_GROUP, actor=d),
            lambda d=drained: store.initialize_project(actor=d, updated_at=_T0),
            lambda d=drained: store.register_machine(reg_req, actor=d),
        ):
            with pytest.raises(kernel.CapabilityDeniedError):
                call()

    # CLI_DRAIN & WORKER(CLI_DRAIN) ALLOWED the permitted #10 reconciliation operations (never CapabilityDeniedError).
    for drained in (cli_drain, worker_cli_drain):
        assert store.ack_release_due(task_id, "rel-none", actor=drained).status == "not_found"
        assert store.close_unconsumed_launch(close_req, actor=drained).status == "not_active"
        with pytest.raises(kernel.ConflictError):
            store.commit_terminal(term_req, actor=drained)
        with pytest.raises(kernel.ConflictError):
            store.commit_historical_terminal(hist_req, actor=drained)
        with pytest.raises(kernel.ConflictError):
            store.expire_prelaunch_claim(expire_req, reclaimer_clock=_clock(), actor=drained)

    # CLI (ADVANCE_OBLIGATION without PUBLISH_EXECUTION_STATE/RECONCILE_SETTLED_CLEANUP) denied expire/close.
    with pytest.raises(kernel.CapabilityDeniedError):
        store.expire_prelaunch_claim(expire_req, reclaimer_clock=_clock(), actor=cli)
    with pytest.raises(kernel.CapabilityDeniedError):
        store.close_unconsumed_launch(close_req, actor=cli)

    # LIVE_AGENT (lacks MUTATE_QUEUE_CONTROL) denied standalone cancel_task.
    with pytest.raises(kernel.CapabilityDeniedError):
        store.cancel_task(task_id, terminate_running=False, actor=live_agent)

    # CLI_DRAIN & WORKER(CLI_DRAIN) ALLOWED resolve_or_seal_tx(execution_reconcile).
    for drained in (cli_drain, worker_cli_drain):
        res = store.resolve_or_seal_tx(
            ReconcileTxRequest(
                task_id=task_id,
                tx_id=kernel.TxId(f"tx-drain-rec-{drained.principal.value}"),
                subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                mode="execution_reconcile",
            ),
            actor=drained,
        )
        assert res.decision is kernel.TxDecisionStatus.SEALED_REJECTED

    # CLI denied commit_claim & consume_launch.
    with pytest.raises(kernel.CapabilityDeniedError):
        store.commit_claim(claim_req, actor=cli)

    # LIVE_AGENT passes capability gate for advance_group_cancel_step (returns no-op on non-existent barrier).
    step_out = store.advance_group_cancel_step(
        GroupCancelStepRequest(group_name=_GROUP, obligation_id=kernel.OperationId("obl-missing-gc")),
        budget=_budget(items_limit=8),
        actor=live_agent,
    )
    assert step_out.status == "noop_stale"

    # CLI_DRAIN allowed record_cleanup_ack capability gate (rejected for missing obligation, not CapabilityDeniedError).
    drain_ack = store.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=kernel.OperationId("obl-missing-ack"),
            task_id=task_id,
            machine_name=_MACHINE,
            proof_kind="cleanup_receipt",
            receipt_id="rcpt-drain-1",
            receipt_digest=_digest("drain-1"),
            verified_attempt_ids=frozenset(),
            acknowledged_at="2026-12-21T12:00:00Z",
        ),
        actor=cli_drain,
    )
    assert drain_ack.status == "rejected"

    # WORKER(LIVE_AGENT) without SEND_SIGNAL passes capability gate for commit_termination_signal.
    assert kernel.PrincipalCapabilities.SEND_SIGNAL not in worker_live_no_sig.capabilities
    with pytest.raises(kernel.ConflictError):
        store.commit_termination_signal(
            CommitTerminationRequest(
                task_id=task_id,
                attempt_id=kernel.AttemptId(task_id, 9),
                fencing_token=kernel.FencingToken(9),
                decision_id="dec-cap-9",
                signal_digest=_digest("cap-sig"),
                process_identity=kernel.ProcessIdentity(
                    host_id=_HOST,
                    boot_id=_BOOT,
                    pid_ns=4026531836,
                    wrapper_pid=100,
                    wrapper_start_ticks=200,
                    process_group_id=101,
                    process_group_start_ticks=201,
                ),
            ),
            actor=worker_live_no_sig,
        )


def test_project_all_exports_and_import_hygiene() -> None:
    exported = project.__all__
    assert isinstance(exported, tuple)
    assert len(exported) == len(set(exported))
    assert list(exported) == sorted(exported)
    assert not [name for name in exported if name.startswith("_")]

    for name in exported:
        assert hasattr(project, name), f"Missing exported attribute: project.{name}"

    pkg_dir = Path(project.__file__).parent
    expected_lock_ranks: set[str] = set()
    for py_file in sorted(pkg_dir.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.startswith("Shared") and node.name.endswith("LockRank"):
                expected_lock_ranks.add(node.name)

    assert len(expected_lock_ranks) >= 10
    missing_ranks = expected_lock_ranks - set(exported)
    assert not missing_ranks, f"Missing Shared*LockRank exports: {sorted(missing_ranks)}"

    # Verify strict relative-only import hygiene in store.py and __init__.py.
    for target_name in ("store.py", "__init__.py"):
        tree = ast.parse((pkg_dir / target_name).read_text(encoding="utf-8"), filename=target_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module and "qexp" in node.module:
                    raise AssertionError(f"Absolute qexp import in {target_name}: {node.module}")
                if node.level == 2 and node.module:
                    top = node.module.split(".")[0]
                    assert top in {"kernel", "storage"}, (
                        f"Forbidden sibling package import in {target_name}: {node.module}"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert "qexp" not in alias.name, f"Absolute qexp import in {target_name}: {alias.name}"
