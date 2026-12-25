"""Focused regression tests for Round-3 qexp submission & claim fixes.

Covers:
- A-1 (P0): Concurrent worker drain/removal vs Group submission aborts cleanly
  before PREPARED -> COMMITTED; already-COMMITTED manifests materialize cleanly
  without reactivating draining/removing workers or deadlocking; existing active
  workers are omitted from pending_submission.worker_delta.
- A-2 (P1): completed_high_watermark does not block independently retried Tasks
  from being claimed after a completed group cancel.
- A-5 (P1): BOUNDED_LEASE commit_claim writes initial lease.<token>.json before
  Task CAS publish and cleans up the unused lease file if the CAS loses.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest, _group_barrier_blocks_seq
from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest
from qqtools.plugins.qexp.project.group_cell import CancellationBarrier, GroupWorkerEntry
from qqtools.plugins.qexp.project.group_control import GroupCancelStepRequest
from qqtools.plugins.qexp.project.lease import read_task_lease
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

_BOOT = kernel.BootId("11111111-1111-4111-8111-111111111111")
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_T0 = datetime(2026, 12, 24, 9, 0, 0, tzinfo=timezone.utc)


def _cli_actor(machine: kernel.MachineName = _M1) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine)


def _agent_actor(
    machine: kernel.MachineName = _M1,
    *,
    runtime_id: str = "1" * 64,
    gen: str = "gen-0001",
) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=kernel.RuntimeId(runtime_id),
        registration_generation=kernel.Incarnation(gen),
        executor_epoch=kernel.Epoch(1),
    )


def _clock(obs_id: str, *, at: datetime = _T0, mono: float = 100.0) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=at,
        monotonic_observed_at=mono,
        boot_id=_BOOT,
        lower_error_seconds=-0.005,
        upper_error_seconds=0.005,
        max_drift_rate=0.0,
        provider_margin_seconds=0.002,
    )


def _init_store(tmp_path: Path, *, now_utc: datetime = _T0) -> tuple[Path, project.ProjectStore]:
    root = tmp_path / "proj" / ".qexp"
    durable = storage.DurableStore()
    project.initialize_shared_root(root, storage=durable, created_at=now_utc)
    base_store = project.ProjectStore(
        root,
        storage=durable,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: now_utc,
    )
    sink = ProjectionSinkImpl(base_store, default_actor=_cli_actor(), storage=durable, locks=base_store.locks)
    store = project.ProjectStore(
        root,
        storage=durable,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: now_utc,
    )
    for idx, mach in enumerate((_M1, _M2), start=1):
        actor = _agent_actor(mach, runtime_id=f"{idx}" * 64, gen=f"gen-{idx:04d}")
        store.register_machine(
            RegisterMachineRequest(
                machine_name=mach,
                runtime_id=kernel.RuntimeId(f"{idx}" * 64),
                shared_root=root,
                host_id=kernel.HostId(f"host-{idx}"),
                registration_generation=kernel.Incarnation(f"gen-{idx:04d}"),
                now_utc=now_utc,
            ),
            actor=actor,
        )
    return root, store


def _make_item(
    task_id: str,
    *,
    placement: kernel.TaskPlacement | None = None,
    gpus: int = 1,
) -> SubmissionItemInput:
    return SubmissionItemInput(
        task_id=kernel.TaskId(task_id),
        name=f"t-{task_id}",
        command=("echo", "hi"),
        working_directory="/tmp",
        lane=kernel.Lane.GPU if gpus > 0 else kernel.Lane.CPU,
        requested_gpus=gpus if gpus > 0 else None,
        requested_cpus=1 if gpus == 0 else None,
        placement=placement or kernel.TaskPlacement(kernel.PlacementMode.GROUP),
    )


def _create_group_with_workers(
    store: project.ProjectStore,
    group_name: kernel.GroupName,
    *,
    op_id: str,
    task_id: str,
    workers: tuple[kernel.MachineName, ...] = (_M1, _M2),
) -> kernel.TaskId:
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId(op_id),
            idempotency_key=f"idem-{op_id}",
            target_group=group_name,
            create_group=True,
            worker_delta={m.value: {"scheduling_role": "primary", "gpu_limit_gpus": None} for m in workers},
            items=(_make_item(task_id),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert res.status == "committed"
    return kernel.TaskId(task_id)


# ---------------------------------------------------------------------------
# A-1: Concurrent worker removal vs Group submission
# ---------------------------------------------------------------------------


def test_a1_pending_worker_delta_omits_existing_active_workers(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a1-delta")
    _create_group_with_workers(store, gname, op_id="op-a1-seed", task_id="000000000001", workers=(_M1,))

    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a1-sub2"),
            idempotency_key="idem-a1-sub2",
            target_group=gname,
            worker_delta={
                _M1.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
                _M2.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
            },
            items=(_make_item("000000000002"),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )

    def _stop_before_commit(pt: str) -> None:
        if pt == "before_manifest_commit":
            raise RuntimeError("stop-before-commit")

    with pytest.raises(RuntimeError, match="stop-before-commit"):
        store._services().submission_service.continue_submission(  # noqa: SLF001
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=_cli_actor(),
            updated_at=_T0,
            failpoint=_stop_before_commit,
        )

    group = store.reader.read_group(gname, ensure_durable=True)
    assert group is not None and group.pending_submission is not None
    # Existing active worker gpu-01 must NOT be repeated in pending_worker_delta.
    assert set(group.pending_submission.worker_delta.keys()) == {_M2.value}


def test_a1_before_manifest_commit_concurrent_worker_removal_aborts_cleanly(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a1-abort")
    _create_group_with_workers(store, gname, op_id="op-a1-seed2", task_id="000000000011", workers=(_M1, _M2))

    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a1-race"),
            idempotency_key="idem-a1-race",
            target_group=gname,
            expected_active_workers=(_M1.value, _M2.value),
            worker_delta={
                _M1.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
                _M2.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
            },
            items=(_make_item("000000000012"),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )

    def _drain_m2_before_commit(pt: str) -> None:
        if pt == "before_manifest_commit":
            store.begin_worker_removal(
                gname,
                _M2,
                terminate_running=False,
                actor=_cli_actor(),
                updated_at=_T0,
            )

    with pytest.raises(kernel.ConflictError) as exc_info:
        store._services().submission_service.continue_submission(  # noqa: SLF001
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=_cli_actor(),
            updated_at=_T0,
            failpoint=_drain_m2_before_commit,
        )
    assert exc_info.value.code == "worker_not_active"

    sub_svc = store._services().submission_service  # noqa: SLF001
    manifest = sub_svc._pages.read_manifest(prep.operation_id, ensure_durable=True)  # noqa: SLF001
    assert manifest is not None
    assert manifest.state == "ABORTED"
    assert manifest.aborted_reason == "worker_not_active"

    group = store.reader.read_group(gname, ensure_durable=True)
    assert group is not None
    assert group.pending_submission is None
    assert group.worker_set[_M2.value].state in ("draining", "removing")

    # Group remains usable for subsequent submissions on the remaining active worker.
    follow_prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a1-follow"),
            idempotency_key="idem-a1-follow",
            target_group=gname,
            items=(_make_item("000000000013"),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    follow_res = store.continue_submission(
        follow_prep.operation_id,
        kernel.ExpectedRevision(follow_prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert follow_res.status == "committed"


def test_a1_committed_manifest_materializes_without_reactivating_draining_worker(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a1-mat")
    _create_group_with_workers(store, gname, op_id="op-a1-seed3", task_id="000000000021", workers=(_M1, _M2))

    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a1-committed"),
            idempotency_key="idem-a1-committed",
            target_group=gname,
            worker_delta={
                _M1.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
                _M2.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
            },
            items=(_make_item("000000000022"),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )

    def _drain_after_commit(pt: str) -> None:
        if pt == "after_manifest_commit":
            # Simulate a concurrent worker drain landing after the manifest is already COMMITTED
            # before _materialize_committed_group executes.
            store.begin_worker_removal(
                gname,
                _M2,
                terminate_running=False,
                actor=_cli_actor(),
                updated_at=_T0,
            )

    res = store._services().submission_service.continue_submission(  # noqa: SLF001
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
        failpoint=_drain_after_commit,
    )
    assert res.status == "committed"

    group = store.reader.read_group(gname, ensure_durable=True)
    assert group is not None
    assert group.pending_submission is None
    # Existing draining/removing worker must NEVER be reactivated.
    assert group.worker_set[_M2.value].state in ("draining", "removing")
    assert group.worker_set[_M1.value].state == "active"

    # Direct unit verification of _apply_worker_delta flag behavior.
    from qqtools.plugins.qexp.project.submission import _apply_worker_delta

    workers = {
        _M2.value: GroupWorkerEntry(
            state="draining",
            scheduling_role="primary",
            gpu_limit_gpus=None,
            state_epoch=1,
            removal_obligation_id=None,
        )
    }
    delta = {_M2.value: {"scheduling_role": "primary", "gpu_limit_gpus": None, "state": "active"}}
    with pytest.raises(kernel.ConflictError, match="cannot be added via submission"):
        _apply_worker_delta(workers, delta)
    updated, changed = _apply_worker_delta(workers, delta, allow_non_active_existing=True)
    assert not changed
    assert updated[_M2.value].state == "draining"


# ---------------------------------------------------------------------------
# A-2: completed_high_watermark must not block retried Tasks
# ---------------------------------------------------------------------------


def test_a2_group_barrier_blocks_only_active_barriers(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a2-unit")
    _create_group_with_workers(store, gname, op_id="op-a2-seed", task_id="000000000031", workers=(_M1,))
    group = store.reader.read_group(gname, ensure_durable=True)
    assert group is not None

    # Simulate completed_high_watermark = 5 with no active barriers: must NOT block seq 1.
    from dataclasses import replace

    group_hw = replace(group, completed_high_watermark=5, cancellation_barriers=())
    assert _group_barrier_blocks_seq(group_hw, 1) is False
    assert _group_barrier_blocks_seq(group_hw, 5) is False

    # Active barrier covering seq 3: blocks seq 1..3, not seq 4.
    from qqtools.plugins.qexp.project.group_cell import compute_group_epoch_digest

    active_barrier = CancellationBarrier(
        obligation_id=kernel.OperationId("obl-bar-1"),
        high_watermark=3,
        terminate_running=False,
        state="active",
    )
    active_digest = compute_group_epoch_digest(
        group_name=group.name,
        dispatch_state=group.dispatch_state,
        dispatch_epoch=group.dispatch_epoch,
        worker_set_epoch=group.worker_set_epoch,
        worker_set=group.worker_set,
        cancellation_barriers=(active_barrier,),
    )
    group_active = replace(
        group,
        completed_high_watermark=0,
        cancellation_barriers=(active_barrier,),
        group_epoch_digest=active_digest,
    )
    assert _group_barrier_blocks_seq(group_active, 3) is True
    assert _group_barrier_blocks_seq(group_active, 4) is False


def test_a2_retry_after_completed_group_cancel_can_be_claimed(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a2-flow")
    tid = _create_group_with_workers(store, gname, op_id="op-a2-flow-seed", task_id="000000000041", workers=(_M1,))
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")

    # Claim and terminate the task as failed.
    claim1 = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-a2-claim-1"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-a2-1"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim1.status == "committed" and claim1.active_claim is not None

    term = store.commit_terminal(
        CommitTerminalRequest(
            task_id=tid,
            attempt_id=claim1.active_claim.attempt_id,
            fencing_token=claim1.active_claim.fencing_token,
            terminal_phase="failed",
            exit_code=1,
            completed_at=_T0,
            tx_id=kernel.TxId("tx-a2-term-1"),
        ),
        actor=agent,
    )
    assert term.task.phase == "failed"

    # Run group cancel to completion so completed_high_watermark >= tid.group_seq.
    started = store.begin_group_cancel(
        gname,
        terminate_running=False,
        actor=_cli_actor(),
        updated_at=_T0,
    )
    step_req = GroupCancelStepRequest(
        group_name=gname,
        obligation_id=started.obligation_id,
        tx_id=kernel.TxId("tx-a2-gc-step"),
        updated_at=_T0,
    )
    ticks = [0]

    def _clock_ns() -> int:
        ticks[0] += 1_000
        return ticks[0]

    step_res = store.advance_group_cancel_step(
        step_req,
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(items_limit=64, operations_limit=256),
            clock_ns=_clock_ns,
        ),
        actor=_cli_actor(),
    )
    assert step_res.status == "completed"

    done_group = store.reader.read_group(gname, ensure_durable=True)
    task_before_retry = store.reader.read_task(tid, ensure_durable=True)
    assert done_group is not None and task_before_retry is not None
    assert task_before_retry.group_seq is not None
    assert done_group.completed_high_watermark >= task_before_retry.group_seq

    # Independently retry the failed task and verify it can be claimed.
    retried = store.retry_task(tid, actor=_cli_actor(), updated_at=_T0)
    assert retried.phase == "queued"

    claim2 = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-a2-claim-2"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-a2-2"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim2.status == "committed"


# ---------------------------------------------------------------------------
# A-5: BOUNDED_LEASE writes initial lease.<token>.json before Task CAS publish
# ---------------------------------------------------------------------------


def test_a5_bounded_lease_writes_lease_before_cas_and_cleans_up_on_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, store = _init_store(tmp_path)
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a5"),
            idempotency_key="idem-a5",
            items=(_make_item("000000000051", placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,))),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert res.status == "committed"
    tid = kernel.TaskId("000000000051")
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    claim_svc = store._services().execution_claim_service  # noqa: SLF001
    layout = project.ProjectLayout(root)
    orig_publish = claim_svc._publish_task_cas_and_classify  # noqa: SLF001

    observed_lease_before_cas: list[bool] = []

    def _spy_publish_won(*args: Any, **kwargs: Any) -> Any:
        task_arg = kwargs["task"]
        token = kernel.FencingToken(task_arg.fencing_epoch + 1)
        lease = read_task_lease(layout, storage=store._storage, task_id=tid, fencing_token=token)  # noqa: SLF001
        observed_lease_before_cas.append(lease is not None and lease.lease_seq == 1)
        return orig_publish(*args, **kwargs)

    monkeypatch.setattr(claim_svc, "_publish_task_cas_and_classify", _spy_publish_won)

    out_won = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-a5-win"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-a5-win"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock("obs-a5-win"),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert out_won.status == "committed" and out_won.lease is not None
    assert observed_lease_before_cas == [True]

    # Now verify cleanup when CAS loses on a fresh task.
    prep2 = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a5-2"),
            idempotency_key="idem-a5-2",
            items=(_make_item("000000000052", placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,))),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    res2 = store.continue_submission(
        prep2.operation_id,
        kernel.ExpectedRevision(prep2.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert res2.status == "committed"
    tid2 = kernel.TaskId("000000000052")
    lost_tokens: list[kernel.FencingToken] = []

    def _spy_publish_lost(*args: Any, **kwargs: Any) -> Any:
        task_arg = kwargs["task"]
        token = kernel.FencingToken(task_arg.fencing_epoch + 1)
        lost_tokens.append(token)
        assert layout.task_lease_file(tid2, token).exists()
        return ("conflict", None, None, project.project_reason(project.ProjectReasonCode.CAS_CONFLICT))

    monkeypatch.setattr(claim_svc, "_publish_task_cas_and_classify", _spy_publish_lost)

    out_lost = store.commit_claim(
        CommitClaimRequest(
            task_id=tid2,
            tx_id=kernel.TxId("tx-a5-lost"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-a5-lost"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock("obs-a5-lost"),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert out_lost.status == "conflict"
    assert len(lost_tokens) == 1
    assert not layout.task_lease_file(tid2, lost_tokens[0]).exists()


def test_a5_unknown_cas_preserves_lease_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, store = _init_store(tmp_path)
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a5-unk"),
            idempotency_key="idem-a5-unk",
            items=(_make_item("000000000061", placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,))),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert res.status == "committed"
    tid = kernel.TaskId("000000000061")
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    claim_svc = store._services().execution_claim_service  # noqa: SLF001
    layout = project.ProjectLayout(root)
    unk_tokens: list[kernel.FencingToken] = []

    def _spy_publish_unknown(*args: Any, **kwargs: Any) -> Any:
        task_arg = kwargs["task"]
        token = kernel.FencingToken(task_arg.fencing_epoch + 1)
        unk_tokens.append(token)
        assert layout.task_lease_file(tid, token).exists()
        return ("unknown", None, None, project.project_reason(project.ProjectReasonCode.TX_INDETERMINATE))

    monkeypatch.setattr(claim_svc, "_publish_task_cas_and_classify", _spy_publish_unknown)

    out_unk = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-a5-unk"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-a5-unk"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock("obs-a5-unk"),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert out_unk.status == "unknown"
    assert len(unk_tokens) == 1
    # P0 invariant: never unlink lease.<token>.json on indeterminate CAS outcome.
    assert layout.task_lease_file(tid, unk_tokens[0]).exists()


def test_a5_same_token_cas_replay_returns_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, store = _init_store(tmp_path)
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a5-rep"),
            idempotency_key="idem-a5-rep",
            items=(_make_item("000000000062", placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,))),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert res.status == "committed"
    tid = kernel.TaskId("000000000062")
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    claim_svc = store._services().execution_claim_service  # noqa: SLF001
    layout = project.ProjectLayout(root)
    orig_publish = claim_svc._publish_task_cas_and_classify  # noqa: SLF001

    def _spy_publish_replay(*args: Any, **kwargs: Any) -> Any:
        status, res_task, _replay, reason = orig_publish(*args, **kwargs)
        assert status == "won" and res_task is not None
        decision = res_task.tx_decisions.hot["tx-a5-rep"]
        return ("replayed", res_task, decision, reason)

    monkeypatch.setattr(claim_svc, "_publish_task_cas_and_classify", _spy_publish_replay)

    out_rep = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-a5-rep"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-a5-rep"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock("obs-a5-rep"),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert out_rep.status == "replayed"
    assert out_rep.active_claim is not None
    assert out_rep.lease is not None
    assert out_rep.lease.fencing_token == out_rep.active_claim.fencing_token
    assert layout.task_lease_file(tid, out_rep.lease.fencing_token).exists()


def test_a1_purged_worker_from_expected_active_workers_aborts_cleanly(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a1-purge")
    _create_group_with_workers(store, gname, op_id="op-a1-pseed", task_id="000000000071", workers=(_M1, _M2))

    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a1-purge"),
            idempotency_key="idem-a1-purge",
            target_group=gname,
            expected_active_workers=(_M1.value, _M2.value),
            items=(_make_item("000000000072"),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )

    def _purge_m2_before_commit(pt: str) -> None:
        if pt == "before_manifest_commit":
            cur = store.reader.read_group(gname, ensure_durable=True)
            assert cur is not None
            remaining = {k: v for k, v in cur.worker_set.items() if k != _M2.value}
            groups = store._services().submission_service._groups  # noqa: SLF001
            payload = groups.prepare_group_write(
                group_name=gname,
                tx_id=kernel.TxId("tx-a1-purge-m2"),
                dispatch_state=cur.dispatch_state,
                dispatch_epoch=cur.dispatch_epoch,
                worker_set_epoch=cur.worker_set_epoch + 1,
                next_seq=cur.next_seq,
                pending_submission=cur.pending_submission,
                member_intervals_hot=cur.member_intervals_hot,
                intervals_root=cur.intervals_root,
                worker_set=remaining,
                cancellation_barriers=cur.cancellation_barriers,
                completed_high_watermark=cur.completed_high_watermark,
                observation_policy=cur.observation_policy,
                updated_at="2026-12-24T09:00:00Z",
                actor=_cli_actor(),
            )
            cell = groups.cell(gname)
            target_rev = cur.rev.value + 1
            with store.locks.exclusive(store.locks.group_key(gname)):
                out = cell.cas_publish(
                    cur.rev.value,
                    payload,
                    tx_id="tx-a1-purge-m2",
                    commit_nonce="a1purge0000000000000000000000001",
                    causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                        head_rev, target_rev, nonce
                    ),
                    expected_incarnation=cur.cell_incarnation.value,
                )
            assert out.__class__.__name__ != "Lost"

    with pytest.raises(kernel.ConflictError) as exc_info:
        store._services().submission_service.continue_submission(  # noqa: SLF001
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=_cli_actor(),
            updated_at=_T0,
            failpoint=_purge_m2_before_commit,
        )
    assert exc_info.value.code == "worker_not_active"

    group = store.reader.read_group(gname, ensure_durable=True)
    assert group is not None
    assert group.pending_submission is None
    assert _M2.value not in group.worker_set
    assert group.worker_set[_M1.value].state == "active"


def test_a1_create_group_with_expected_active_workers_succeeds(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a1-new-exp")
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a1-new-exp"),
            idempotency_key="idem-a1-new-exp",
            target_group=gname,
            create_group=True,
            expected_active_workers=(_M1.value, _M2.value),
            worker_delta={
                _M1.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
                _M2.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
            },
            items=(_make_item("000000000081"),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert res.status == "committed"
    group = store.reader.read_group(gname, ensure_durable=True)
    assert group is not None
    assert set(group.worker_set.keys()) == {_M1.value, _M2.value}
    assert all(w.state == "active" for w in group.worker_set.values())


def test_a1_purged_delta_worker_without_expected_active_workers_aborts_cleanly(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    gname = kernel.GroupName("grp-a1-purge-delta")
    _create_group_with_workers(store, gname, op_id="op-a1-pdseed", task_id="000000000091", workers=(_M1, _M2))

    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId("op-a1-pd"),
            idempotency_key="idem-a1-pd",
            target_group=gname,
            expected_active_workers=None,
            worker_delta={
                _M1.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
                _M2.value: {"scheduling_role": "primary", "gpu_limit_gpus": None},
            },
            items=(_make_item("000000000092"),),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )

    def _purge_m2_before_commit(pt: str) -> None:
        if pt == "before_manifest_commit":
            cur = store.reader.read_group(gname, ensure_durable=True)
            assert cur is not None
            remaining = {k: v for k, v in cur.worker_set.items() if k != _M2.value}
            groups = store._services().submission_service._groups  # noqa: SLF001
            payload = groups.prepare_group_write(
                group_name=gname,
                tx_id=kernel.TxId("tx-a1-pd-purge-m2"),
                dispatch_state=cur.dispatch_state,
                dispatch_epoch=cur.dispatch_epoch,
                worker_set_epoch=cur.worker_set_epoch + 1,
                next_seq=cur.next_seq,
                pending_submission=cur.pending_submission,
                member_intervals_hot=cur.member_intervals_hot,
                intervals_root=cur.intervals_root,
                worker_set=remaining,
                cancellation_barriers=cur.cancellation_barriers,
                completed_high_watermark=cur.completed_high_watermark,
                observation_policy=cur.observation_policy,
                updated_at="2026-12-24T09:00:00Z",
                actor=_cli_actor(),
            )
            cell = groups.cell(gname)
            target_rev = cur.rev.value + 1
            with store.locks.exclusive(store.locks.group_key(gname)):
                out = cell.cas_publish(
                    cur.rev.value,
                    payload,
                    tx_id="tx-a1-pd-purge-m2",
                    commit_nonce="a1pdpurge00000000000000000000001",
                    causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                        head_rev, target_rev, nonce
                    ),
                    expected_incarnation=cur.cell_incarnation.value,
                )
            assert out.__class__.__name__ != "Lost"

    with pytest.raises(kernel.ConflictError) as exc_info:
        store._services().submission_service.continue_submission(  # noqa: SLF001
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=_cli_actor(),
            updated_at=_T0,
            failpoint=_purge_m2_before_commit,
        )
    assert exc_info.value.code == "worker_not_active"

    group = store.reader.read_group(gname, ensure_durable=True)
    assert group is not None
    assert group.pending_submission is None
    assert _M2.value not in group.worker_set
    assert group.worker_set[_M1.value].state == "active"
