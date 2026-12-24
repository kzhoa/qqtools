"""Focused regression tests for Wave 1 Round-2 qexp audit fixes.

Covers:
- RT #5: Bounded-lease authorization & renewal fail closed without fresh healthy clock_observation.
- RT #6: CommitClaimRequest group/worker epoch checks & worker scheduling_role vs admitted_as_borrow.
- RT #17: Gather competitor claims use gather_target_group_gpu_usage independently of candidate group_gpu_usage.
- RT #7 + CLI #17: Gather auto-release on cancel, pause, placement retarget, stale-slot competitor bypass/clear,
  and standalone placement machine registration validation (preview + execution).
- RT #8: supersede_active_attempt control-conflict checks (pending cancel, acked termination, cleanup, removal).
- RT #14: Unconsumed supersession & close_unconsumed persist archive refs/digest; find_terminal_decision_for_attempt
  recognizes supersede only when launch_was_unconsumed=True.
- RT #15: Subsecond UTC preservation in normalize_utc_pair, subsecond clock skew acceptance, and
  expire_prelaunch_claim defaulting now_monotonic to time.monotonic().
- CLI #5: Worker removal scans queued members for structural placement + GPU-width stranding and blocks removal.
- CLI #10: Ordinary retry / group retry restricted to failed-only + selection revision/attempt drift protection.
- CLI #26: group wake durably records group-wake hint & bumps project activity hint.
- CLI #38: task_ops mutation command phase-handle allowlists.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.commands.group_ops import create_group, remove_group_worker, retry_group, wake_group
from qqtools.plugins.qexp.app.commands.models import FrozenTaskTarget, OperationalError, UsageError
from qqtools.plugins.qexp.app.commands.task_ops import (
    CommandStoreOptions,
    cancel_tasks,
    collect_frozen_targets,
    move_tasks,
    pause_tasks,
    resume_tasks,
    retry_tasks,
    set_task_placement,
)
from qqtools.plugins.qexp.project._common import normalize_utc_pair
from qqtools.plugins.qexp.project.execution_claim import (
    AuthorizeLaunchRequest,
    CloseUnconsumedLaunchRequest,
    CommitClaimRequest,
    RenewLeaseRequest,
)
from qqtools.plugins.qexp.project.execution_lifecycle import (
    CommitTerminationRequest,
    ExpirePrelaunchRequest,
    SupersedeRequest,
    SyncRunningRequest,
)
from qqtools.plugins.qexp.project.gather import ArmGatherRequest
from qqtools.plugins.qexp.project.group_cell import GroupWorkerEntry
from qqtools.plugins.qexp.project.locks import LockSpec
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.project.task_cell import TaskCellStore
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

_BOOT = kernel.BootId("11111111-1111-4111-8111-111111111111")
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_T0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)


def _cli_actor(machine: kernel.MachineName = _M1) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine)


def _agent_actor(
    machine: kernel.MachineName = _M1,
    *,
    runtime_id: str = "a" * 64,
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
    store = project.ProjectStore(
        root,
        storage=durable,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: now_utc,
    )
    sink = ProjectionSinkImpl(store, default_actor=_cli_actor(), storage=durable, locks=store.locks)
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


def _submit_one(
    store: project.ProjectStore,
    task_id: str,
    *,
    op_id: str,
    group_name: kernel.GroupName | None = None,
    placement: kernel.TaskPlacement | None = None,
    gpus: int = 1,
) -> kernel.TaskId:
    tid = kernel.TaskId(task_id)
    eff_place = placement or (
        kernel.TaskPlacement(kernel.PlacementMode.GROUP)
        if group_name is not None
        else kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,))
    )
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId(op_id),
            idempotency_key=f"idem-{op_id}",
            target_group=group_name,
            items=(
                SubmissionItemInput(
                    task_id=tid,
                    name=f"t-{task_id}",
                    command=("echo", "hi"),
                    working_directory="/tmp",
                    lane=kernel.Lane.GPU if gpus > 0 else kernel.Lane.CPU,
                    requested_gpus=gpus if gpus > 0 else None,
                    requested_cpus=1 if gpus == 0 else None,
                    placement=eff_place,
                ),
            ),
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
    return tid


# ---------------------------------------------------------------------------
# RT #5: Bounded-lease auth & renewal fail closed without fresh clock_observation
# ---------------------------------------------------------------------------


def test_rt5_bounded_lease_auth_and_renewal_fail_closed_without_clock(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    tid = _submit_one(store, "000000000001", op_id="op-rt5")
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")

    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt5-claim"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt5-1"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock("obs-rt5-1"),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None

    # Renewal without clock_observation must reject (not fall back to persisted clock_evidence).
    renew_missing = store.renew_attempt_lease(
        RenewLeaseRequest(
            task_id=tid,
            attempt_id=claim_out.active_claim.attempt_id,
            fencing_token=claim_out.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt5-1"),
            clock_observation=None,
            lease_ttl_seconds=120.0,
            renewed_at=_T0 + timedelta(seconds=5),
        ),
        actor=agent,
    )
    assert renew_missing.status == "rejected"
    assert renew_missing.reason is not None and renew_missing.reason.code == "missing_clock_observation"

    # Authorize launch without caller_clock must reject for BOUNDED_LEASE.
    auth_missing = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt5-auth-miss"),
            attempt_id=claim_out.active_claim.attempt_id,
            fencing_token=claim_out.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt5-1"),
            launch_id=kernel.LaunchId("lch-rt5-1"),
            caller_clock=None,
            updated_at=_T0 + timedelta(seconds=6),
        ),
        actor=agent,
    )
    assert auth_missing.status == "rejected"
    assert auth_missing.reason is not None and auth_missing.reason.code == "missing_clock_observation"

    # Authorize launch with fresh caller_clock succeeds and transitions to HOLDER_BOUND.
    auth_ok = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt5-auth-ok"),
            attempt_id=claim_out.active_claim.attempt_id,
            fencing_token=claim_out.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt5-1"),
            launch_id=kernel.LaunchId("lch-rt5-1"),
            caller_clock=_clock("obs-rt5-2", at=_T0),
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert auth_ok.status == "authorized"

    # HOLDER_BOUND claim can still authorize_launch (replay) without caller_clock.
    tid2 = _submit_one(store, "000000000002", op_id="op-rt5-hb")
    hb_claim = store.commit_claim(
        CommitClaimRequest(
            task_id=tid2,
            tx_id=kernel.TxId("tx-rt5-hb-claim"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt5-2"),
            assigned_gpus=(1,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert hb_claim.status == "committed" and hb_claim.active_claim is not None
    hb_auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid2,
            tx_id=kernel.TxId("tx-rt5-hb-auth"),
            attempt_id=hb_claim.active_claim.attempt_id,
            fencing_token=hb_claim.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt5-2"),
            launch_id=kernel.LaunchId("lch-rt5-2"),
            caller_clock=None,
            updated_at=_T0 + timedelta(seconds=1),
        ),
        actor=agent,
    )
    assert hb_auth.status == "authorized"


# ---------------------------------------------------------------------------
# RT #6: Worker-role & epoch checks under Group lock in commit_claim
# ---------------------------------------------------------------------------


def test_rt6_commit_claim_verifies_worker_epochs_and_scheduling_role(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-rt6")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="borrow", gpu_limit_gpus=2, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    tid = _submit_one(store, "000000000003", op_id="op-rt6", group_name=grp)
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")

    # Borrow worker with admitted_as_borrow=False must be rejected.
    role_mismatch = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt6-role"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt6-1"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            admitted_as_borrow=False,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert role_mismatch.status == "rejected"
    assert role_mismatch.reason is not None and role_mismatch.reason.code == "cas_conflict"

    # Expected worker_set_epoch mismatch must be rejected.
    ws_mismatch = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt6-ws-epoch"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt6-2"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            admitted_as_borrow=True,
            expected_group_worker_set_epoch=999,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert ws_mismatch.status == "rejected"
    assert ws_mismatch.reason is not None and ws_mismatch.reason.code == "cas_conflict"

    # Expected worker_state_epoch mismatch must be rejected.
    w_mismatch = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt6-w-epoch"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt6-3"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            admitted_as_borrow=True,
            expected_worker_state_epoch=999,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert w_mismatch.status == "rejected"
    assert w_mismatch.reason is not None and w_mismatch.reason.code == "cas_conflict"

    # Matching role and epochs succeed.
    grp_agg = store.reader.read_group(grp, ensure_durable=True)
    assert grp_agg is not None
    ok = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt6-ok"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt6-4"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            admitted_as_borrow=True,
            machine_view=kernel.MachineView(
                machine_name=_M1, visible_gpus=(0, 1, 2, 3), reserved_gpus=(), group_usage_known=True
            ),
            expected_group_worker_set_epoch=grp_agg.worker_set_epoch,
            expected_worker_state_epoch=grp_agg.worker_set[_M1.value].state_epoch,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert ok.status == "committed"


# ---------------------------------------------------------------------------
# RT #17: Gather competitor uses gather_target_group_gpu_usage
# ---------------------------------------------------------------------------


def test_rt17_gather_competitor_uses_distinct_target_group_gpu_usage(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp_a = kernel.GroupName("grp-a")
    grp_b = kernel.GroupName("grp-b")
    create_group(
        root,
        grp_a,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    create_group(
        root,
        grp_b,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=1, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    t_gather = _submit_one(store, "000000000010", op_id="op-rt17-a", group_name=grp_a, gpus=2)
    t_comp = _submit_one(store, "000000000011", op_id="op-rt17-b", group_name=grp_b, gpus=1)

    view = kernel.MachineView(
        machine_name=_M1,
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(0,),
    )
    arm_out = store.arm_gather(
        ArmGatherRequest(
            task_id=t_gather,
            machine_name=_M1,
            machine_view=view,
            group_gpu_usage=1,
            group_gpu_limit=2,
            authority_known=True,
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert arm_out.status == "armed"

    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    # Candidate is in grp_b with group_gpu_usage=0 (fits limit=1), while grp_a has gather_target_group_gpu_usage=1.
    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=t_comp,
            tx_id=kernel.TxId("tx-rt17-comp"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt17"),
            assigned_gpus=(1,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            machine_view=view,
            group_gpu_usage=0,
            group_gpu_limit=2,
            gather_target_group_gpu_usage=1,
            gather_target_group_name=grp_a.value,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim_out.status == "committed"


# ---------------------------------------------------------------------------
# RT #7 + CLI #17: Gather auto-release on cancel, pause, placement retarget + stale slot + standalone check
# ---------------------------------------------------------------------------


def test_rt7_cli17_gather_auto_release_and_standalone_machine_validation(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    view = kernel.MachineView(machine_name=_M1, visible_gpus=(0, 1))

    # 1. Cancel auto-releases Gather overlay & slot.
    t_cancel = _submit_one(
        store,
        "000000000020",
        op_id="op-g-cancel",
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1, _M2)),
        gpus=2,
    )
    assert (
        store.arm_gather(
            ArmGatherRequest(task_id=t_cancel, machine_name=_M1, machine_view=view, authority_known=True),
            actor=_cli_actor(),
            updated_at=_T0,
        ).status
        == "armed"
    )
    store.cancel_task(t_cancel, terminate_running=False, actor=_cli_actor(), updated_at=_T0)
    assert store.reader.read_task(t_cancel).scheduling.gather is None  # type: ignore[union-attr]
    assert store.reader.read_gather_slot(_M1).phase == "IDLE"

    # 2. Pause auto-releases Gather overlay & slot.
    t_pause = _submit_one(
        store,
        "000000000021",
        op_id="op-g-pause",
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1, _M2)),
        gpus=2,
    )
    assert (
        store.arm_gather(
            ArmGatherRequest(task_id=t_pause, machine_name=_M1, machine_view=view, authority_known=True),
            actor=_cli_actor(),
            updated_at=_T0,
        ).status
        == "armed"
    )
    assert store.pause_tasks((t_pause,), actor=_cli_actor(), updated_at=_T0).updated_count == 1
    assert store.reader.read_task(t_pause).scheduling.gather is None  # type: ignore[union-attr]
    assert store.reader.read_gather_slot(_M1).phase == "IDLE"

    # 3. Placement retarget away from Gather machine auto-releases Gather overlay & slot.
    t_place = _submit_one(
        store,
        "000000000022",
        op_id="op-g-place",
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1, _M2)),
        gpus=2,
    )
    assert (
        store.arm_gather(
            ArmGatherRequest(task_id=t_place, machine_name=_M1, machine_view=view, authority_known=True),
            actor=_cli_actor(),
            updated_at=_T0,
        ).status
        == "armed"
    )
    assert (
        store.set_task_placement(
            t_place,
            kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,)),
            actor=_cli_actor(),
            updated_at=_T0,
        ).updated_count
        == 1
    )
    assert store.reader.read_task(t_place).scheduling.gather is None  # type: ignore[union-attr]
    assert store.reader.read_gather_slot(_M1).phase == "IDLE"

    # 4. Standalone placement set rejects nonexistent machine in both dry-run and execution.
    bad_place = kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (kernel.MachineName("no-such-gpu"),))
    dry_res = set_task_placement(root, t_place, bad_place, dry_run=True, actor=_cli_actor(), store=store)
    assert dry_res.failed_count == 1
    exec_res = set_task_placement(root, t_place, bad_place, dry_run=False, actor=_cli_actor(), store=store)
    assert exec_res.failed_count == 1

    # 5. Stale ACTIVE Gather slot whose target was paused directly does not block competitor and clears slot.
    t_stale = _submit_one(
        store,
        "000000000023",
        op_id="op-g-stale",
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)),
        gpus=2,
    )
    t_comp = _submit_one(
        store,
        "000000000024",
        op_id="op-g-comp",
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)),
        gpus=1,
    )
    assert (
        store.arm_gather(
            ArmGatherRequest(task_id=t_stale, machine_name=_M1, machine_view=view, authority_known=True),
            actor=_cli_actor(),
            updated_at=_T0,
        ).status
        == "armed"
    )
    # Simulate crashed pause leaving Gather slot ACTIVE while task is paused.
    t_stale_agg = store.reader.read_task(t_stale, ensure_durable=True)
    assert t_stale_agg is not None and t_stale_agg.rev is not None
    paused_payload = {
        **t_stale_agg.to_payload(),
        "scheduling": {
            **t_stale_agg.to_payload()["scheduling"],
            "paused": True,
            "paused_at": "2026-12-22T10:00:00Z",
        },
    }
    ProjectTx(
        store.layout,
        project_id=store.reader.read_project_identity().project_id,
        storage=storage.DurableStore(),
        locks=store.locks,
        require_class_a_for_multiwriter=False,
    ).run_cell_tx(
        locks=(LockSpec(store.locks.task_key(t_stale), mode="exclusive"),),
        scope_touches=(),
        cell=TaskCellStore(store.layout, storage=storage.DurableStore(), locks=store.locks).cell(t_stale),
        expected_rev=kernel.ExpectedRevision(t_stale_agg.rev),
        tx_id=kernel.TxId("tx-force-pause"),
        build_payload=lambda _snap: (paused_payload, ()),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    comp_claim = store.commit_claim(
        CommitClaimRequest(
            task_id=t_comp,
            tx_id=kernel.TxId("tx-comp-stale"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-comp-stale"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            machine_view=view,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert comp_claim.status == "committed"
    assert store.reader.read_gather_slot(_M1).phase == "IDLE"


# ---------------------------------------------------------------------------
# RT #8 & RT #14: Supersede control-conflict checks & settlement evidence
# ---------------------------------------------------------------------------


def test_rt8_rt14_supersede_conflicts_and_unconsumed_settlement_evidence(tmp_path: Path) -> None:
    _root, store = _init_store(tmp_path)
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")

    # 1. Pending cancellation blocks supersede(target_phase="queued") but allows target_phase="cancelled".
    t1 = _submit_one(store, "000000000030", op_id="op-rt8-1")
    c1 = store.commit_claim(
        CommitClaimRequest(
            task_id=t1,
            tx_id=kernel.TxId("tx-rt8-c1"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt8-1"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert c1.active_claim is not None
    store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=t1,
            tx_id=kernel.TxId("tx-rt8-a1"),
            attempt_id=c1.active_claim.attempt_id,
            fencing_token=c1.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt8-1"),
            launch_id=kernel.LaunchId("lch-rt8-1"),
            updated_at=_T0,
        ),
        actor=agent,
    )
    store.cancel_task(t1, terminate_running=True, actor=_cli_actor(), updated_at=_T0)

    with pytest.raises(kernel.ConflictError) as exc_q:
        store.supersede_active_attempt(
            SupersedeRequest(
                task_id=t1,
                expected_attempt_id=c1.active_claim.attempt_id,
                expected_fencing_token=c1.active_claim.fencing_token,
                target_phase="queued",
                reason="retry_supersede",
                updated_at=_T0,
            ),
            actor=_cli_actor(),
        )
    assert exc_q.value.code == "cancellation_pending"

    # Supersede into "cancelled" succeeds with unconsumed settlement evidence persisted.
    sup_cancel = store.supersede_active_attempt(
        SupersedeRequest(
            task_id=t1,
            expected_attempt_id=c1.active_claim.attempt_id,
            expected_fencing_token=c1.active_claim.fencing_token,
            target_phase="cancelled",
            reason="cancel_supersede",
            updated_at=_T0,
        ),
        actor=_cli_actor(),
    )
    assert sup_cancel.status == "superseded"
    assert sup_cancel.decision is not None
    assert sup_cancel.decision.summary.get("launch_was_unconsumed") is True
    assert "archive_attempt_ref" in sup_cancel.decision.summary
    assert "archive_digest" in sup_cancel.decision.summary
    found = TaskCellStore(
        store.layout, storage=storage.DurableStore(), locks=store.locks
    ).find_terminal_decision_for_attempt(t1, c1.active_claim.attempt_id)
    assert found is not None and found.tx_id == sup_cancel.decision.tx_id

    # 2. Already-acknowledged termination blocks supersede.
    t2 = _submit_one(store, "000000000031", op_id="op-rt8-2")
    c2 = store.commit_claim(
        CommitClaimRequest(
            task_id=t2,
            tx_id=kernel.TxId("tx-rt8-c2"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt8-2"),
            assigned_gpus=(1,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert c2.active_claim is not None
    store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=t2,
            tx_id=kernel.TxId("tx-rt8-a2"),
            attempt_id=c2.active_claim.attempt_id,
            fencing_token=c2.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt8-2"),
            launch_id=kernel.LaunchId("lch-rt8-2"),
            updated_at=_T0,
        ),
        actor=agent,
    )
    proc_id = kernel.ProcessIdentity(
        host_id=kernel.HostId("host-1"),
        boot_id=_BOOT,
        pid_ns=1,
        wrapper_pid=12345,
        wrapper_start_ticks=100,
        process_group_id=12345,
        process_group_start_ticks=100,
    )
    runner_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.RUNNER,
        machine_name=_M1,
        runtime_id=kernel.RuntimeId("1" * 64),
        registration_generation=kernel.Incarnation("gen-0001"),
        executor_epoch=kernel.Epoch(1),
    )
    store.consume_launch(
        kernel.LaunchClaimant(
            runtime_id=kernel.RuntimeId("1" * 64),
            project_id=store.reader.read_project_identity().project_id,
            binding_gen=kernel.Incarnation("gen-0001"),
            acquisition_id=kernel.AcquisitionId("acq-rt8-2"),
            attempt_id=c2.active_claim.attempt_id,
            fencing_token=c2.active_claim.fencing_token,
            launch_id=kernel.LaunchId("lch-rt8-2"),
            runner_nonce=kernel.Nonce("1" * 32),
            host_id=kernel.HostId("host-1"),
            boot_id=_BOOT,
            pid_ns=1,
            wrapper_pid=12345,
            wrapper_start_ticks=100,
        ),
        actor=runner_actor,
        updated_at=_T0,
    )
    store.sync_running_attempt(
        SyncRunningRequest(
            task_id=t2,
            attempt_id=c2.active_claim.attempt_id,
            fencing_token=c2.active_claim.fencing_token,
            process_identity=proc_id,
            running_at=_T0,
        ),
        actor=agent,
    )
    store.commit_termination_signal(
        CommitTerminationRequest(
            task_id=t2,
            attempt_id=c2.active_claim.attempt_id,
            fencing_token=c2.active_claim.fencing_token,
            decision_id="term-dec-1",
            signal_digest=kernel.Digest("a" * 64),
            process_identity=proc_id,
            recorded_at=_T0,
        ),
        actor=agent,
    )
    with pytest.raises(kernel.ConflictError) as exc_ack:
        store.supersede_active_attempt(
            SupersedeRequest(
                task_id=t2,
                expected_attempt_id=c2.active_claim.attempt_id,
                expected_fencing_token=c2.active_claim.fencing_token,
                target_phase="cancelled",
                reason="cancel_supersede",
                updated_at=_T0,
            ),
            actor=_cli_actor(),
        )
    assert exc_ack.value.code == "termination_already_acknowledged"

    # 3. close_unconsumed_launch persists archive refs/digest in decision.summary.
    t3 = _submit_one(store, "000000000032", op_id="op-rt14-close")
    c3 = store.commit_claim(
        CommitClaimRequest(
            task_id=t3,
            tx_id=kernel.TxId("tx-rt14-c3"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt14-3"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert c3.active_claim is not None
    store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=t3,
            tx_id=kernel.TxId("tx-rt14-a3"),
            attempt_id=c3.active_claim.attempt_id,
            fencing_token=c3.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt14-3"),
            launch_id=kernel.LaunchId("lch-rt14-3"),
            updated_at=_T0,
        ),
        actor=agent,
    )
    closed = store.close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=t3,
            tx_id=kernel.TxId("tx-rt14-close"),
            attempt_id=c3.active_claim.attempt_id,
            fencing_token=c3.active_claim.fencing_token,
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt14-3"),
            launch_id=kernel.LaunchId("lch-rt14-3"),
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert closed.status == "closed_unconsumed"
    assert closed.decision is not None
    assert "archive_attempt_ref" in closed.decision.summary
    assert "archive_digest" in closed.decision.summary


# ---------------------------------------------------------------------------
# RT #15: Subsecond UTC preservation & real time.monotonic() in expire_prelaunch_claim
# ---------------------------------------------------------------------------


def test_rt15_subsecond_utc_preservation_and_expire_monotonic_default(tmp_path: Path) -> None:
    subsec_dt = datetime(2026, 12, 22, 10, 0, 3, 800_000, tzinfo=timezone.utc)
    dt_out, str_out = normalize_utc_pair(subsec_dt, "updated_at")
    assert dt_out.microsecond == 800_000
    assert str_out == "2026-12-22T10:00:03Z"

    # Subsecond clock policy (100ms) succeeds when now_fn is 10ms after observed_at.
    now_dt = datetime(2026, 12, 22, 10, 0, 3, 810_000, tzinfo=timezone.utc)
    _root, store = _init_store(tmp_path, now_utc=now_dt)
    store.save_lease_policy(
        kernel.LeasePolicy(
            ttl_seconds=120,
            renew_interval_seconds=10,
            max_clock_skew_seconds=0.1,
            clock_observation_max_age_seconds=30.0,
        ),
        actor=_cli_actor(),
    )
    tid = _submit_one(store, "000000000040", op_id="op-rt15")
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    obs_subsec = _clock("obs-subsec", at=subsec_dt, mono=time.monotonic())
    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-rt15-claim"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-rt15"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs_subsec,
            lease_ttl_seconds=10.0,
        ),
        actor=agent,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None

    # expire_prelaunch_claim defaults now_monotonic to time.monotonic() (not sample's monotonic_observed_at).
    stale_mono_clock = _clock("obs-stale-mono", at=now_dt + timedelta(seconds=60), mono=1.0)
    with pytest.raises(kernel.ConflictError) as exc_stale:
        store.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=claim_out.active_claim.attempt_id,
                fencing_token=claim_out.active_claim.fencing_token,
                expired_at=now_dt + timedelta(seconds=60),
            ),
            reclaimer_clock=stale_mono_clock,
            actor=agent,
        )
    assert exc_stale.value.code == "reclaimer_clock_stale"


# ---------------------------------------------------------------------------
# CLI #5, #10, #26, #38
# ---------------------------------------------------------------------------


def test_cli5_worker_removal_blocks_when_queued_task_would_be_stranded(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-cli5")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=1, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    # Task requires 2 GPUs; _M2 only has gpu_limit_gpus=1, so removing _M1 strands it!
    tid = _submit_one(store, "000000000050", op_id="op-cli5", group_name=grp, gpus=2)

    with pytest.raises(OperationalError) as exc_info:
        remove_group_worker(root, grp, _M1, actor=_cli_actor(), store=store)
    assert exc_info.value.code == "worker_removal_blocked"
    assert tid.value in exc_info.value.details["blocking_task_ids"]
    grp_after = store.reader.read_group(grp, ensure_durable=True)
    assert grp_after is not None and grp_after.worker_set[_M1.value].state == "draining"


def test_cli10_cli26_cli38_retry_wake_and_phase_handle_allowlists(tmp_path: Path) -> None:
    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-cli10")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    t_cancel = _submit_one(store, "000000000060", op_id="op-cli10-c", group_name=grp)
    store.cancel_task(t_cancel, terminate_running=False, actor=_cli_actor(), updated_at=_T0)

    # CLI #10: cancelled task cannot be retried.
    with pytest.raises(kernel.ConflictError) as exc_retry:
        store.retry_task(t_cancel, actor=_cli_actor(), updated_at=_T0)
    assert exc_retry.value.code == "task_not_retryable"

    # CLI #10: retry_tasks detects attempt/rev drift on FrozenTaskTarget.
    t_fail = _submit_one(store, "000000000061", op_id="op-cli10-f", group_name=grp)
    t_fail_agg = store.reader.read_task(t_fail, ensure_durable=True)
    assert t_fail_agg is not None and t_fail_agg.rev is not None
    ProjectTx(
        store.layout,
        project_id=store.reader.read_project_identity().project_id,
        storage=storage.DurableStore(),
        locks=store.locks,
        require_class_a_for_multiwriter=False,
    ).run_cell_tx(
        locks=(LockSpec(store.locks.task_key(t_fail), mode="exclusive"),),
        scope_touches=(),
        cell=TaskCellStore(store.layout, storage=storage.DurableStore(), locks=store.locks).cell(t_fail),
        expected_rev=kernel.ExpectedRevision(t_fail_agg.rev),
        tx_id=kernel.TxId("tx-force-fail"),
        build_payload=lambda _snap: (
            {
                **t_fail_agg.to_payload(),
                "phase": "failed",
                "phase_reason": "exit_1",
            },
            (),
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    stale_frozen = FrozenTaskTarget(
        task_id=t_fail,
        expected_task_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        phase="failed",
    )
    drift_res = retry_tasks(root, (stale_frozen,), activate=False, actor=_cli_actor(), store=store)
    assert drift_res.conflict_count == 1

    # CLI #26: wake_group bumps hints/activity.json without creating a hints/group-wake sidecar.
    wake_res = wake_group(root, grp, allow_volatile_for_test=True, activate_cb=lambda _p: None)
    assert wake_res.group_name == grp.value
    assert not (root / "hints" / "group-wake" / f"{grp.value}.json").exists()
    assert (root / "hints" / "activity.json").exists()

    # CLI #38: task_ops rejects disallowed phase handles before expansion.
    for fn, bad_handle in (
        (lambda: pause_tasks(root, ("@active",), actor=_cli_actor(), store=store), "@active"),
        (lambda: retry_tasks(root, ("@blocked",), activate=False, actor=_cli_actor(), store=store), "@blocked"),
        (lambda: resume_tasks(root, ("@failed",), activate=False, actor=_cli_actor(), store=store), "@failed"),
        (lambda: move_tasks(root, ("@running",), position="front", actor=_cli_actor(), store=store), "@running"),
        (lambda: cancel_tasks(root, ("@failed",), actor=_cli_actor(), store=store), "@failed"),
        (
            lambda: collect_frozen_targets(root, ("@active",), allowed_phase_handles=frozenset({"@queued"})),
            "@active",
        ),
    ):
        with pytest.raises(UsageError) as exc_ph:
            fn()
        assert exc_ph.value.code == "phase_handle_not_allowed", f"Expected phase_handle_not_allowed for {bad_handle}"


# ---------------------------------------------------------------------------
# Astra Medium Batch 1 Re-Audit Regressions: M2, M4a/b/c, S6, S7, S8
# ---------------------------------------------------------------------------


def test_m2_worker_removal_budget_yield_and_stranded_diagnostic_lifecycle(tmp_path: Path) -> None:
    """M2: immediate waiting result with blocking_task_ids at stranded task, cleared on budget yield & resolution."""
    from qqtools.plugins.qexp.project._group_control_types import WorkerRemovalStepRequest
    from qqtools.plugins.qexp.project.obligations import CommitObligationStepRequest, ObligationStore

    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-m2-yield")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=4, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=1, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    t_ok = _submit_one(store, "000000000201", op_id="op-m2-1", group_name=grp, gpus=1)
    t_stranded = _submit_one(store, "000000000202", op_id="op-m2-2", group_name=grp, gpus=2)
    assert t_ok != t_stranded

    started = store.begin_worker_removal(grp, _M1, terminate_running=False, actor=_cli_actor())
    obl_store = ObligationStore(store.layout, storage=storage.DurableStore(), locks=store.locks)
    rec = store.reader.read_obligation_item(started.obligation_id, ensure_durable=True)
    assert rec is not None

    # Step 1: tiny budget hits the stranded task or yields before completing; if it yields on budget,
    # blocking_task_ids must be explicitly empty ().
    step1 = store.complete_worker_removal_step(
        WorkerRemovalStepRequest(
            group_name=grp,
            machine_name=_M1,
            obligation_id=started.obligation_id,
            expected_worker_state_epoch=started.expected_worker_state_epoch,
            terminate_running=False,
            cursor=dict(rec.cursor),
        ),
        budget=kernel.WorkBudget(
            kernel.WorkBudgetPolicy(items_limit=1, initial_batch_size=1),
            clock_ns=time.monotonic_ns,
        ),
        actor=_cli_actor(),
    )
    if step1.status == "progressed":
        assert step1.payload_updates == {"blocking_task_ids": ()}
        commit1 = obl_store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=rec.key,
                tx_id=kernel.TxId("tx-m2-step1"),
                next_state="PENDING",
                next_phase=step1.next_phase,
                next_cursor=step1.next_cursor,
                next_due_at=None,
                payload_updates=step1.payload_updates,
            ),
            actor=_cli_actor(),
        )
        assert commit1.status == "committed" and commit1.record is not None
        rec = commit1.record
        step2 = store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=grp,
                machine_name=_M1,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=False,
                cursor=dict(rec.cursor),
            ),
            budget=kernel.WorkBudget(kernel.WorkBudgetPolicy(items_limit=10), clock_ns=time.monotonic_ns),
            actor=_cli_actor(),
        )
    else:
        step2 = step1

    # Must immediately report waiting with blocking_task_ids=(t_stranded,) and a resumable cursor.
    assert step2.status == "waiting"
    assert step2.payload_updates == {"blocking_task_ids": (t_stranded.value,)}
    commit2 = obl_store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=rec.key,
            tx_id=kernel.TxId("tx-m2-step2"),
            next_state="WAITING",
            next_phase=step2.next_phase,
            next_cursor=step2.next_cursor,
            next_due_at=None,
            payload_updates=step2.payload_updates,
        ),
        actor=_cli_actor(),
    )
    assert commit2.status == "committed" and commit2.record is not None
    rec = commit2.record

    # Resolve the stranded task via cancel; resuming from the saved cursor must clear blocking_task_ids
    # and complete worker removal cleanly.
    store.cancel_task(t_stranded, terminate_running=False, actor=_cli_actor(), updated_at=_T0)
    cur = dict(rec.cursor)
    final_step = None
    for idx in range(5):
        st = store.complete_worker_removal_step(
            WorkerRemovalStepRequest(
                group_name=grp,
                machine_name=_M1,
                obligation_id=started.obligation_id,
                expected_worker_state_epoch=started.expected_worker_state_epoch,
                terminate_running=False,
                cursor=cur,
            ),
            budget=kernel.WorkBudget(kernel.WorkBudgetPolicy(items_limit=10), clock_ns=time.monotonic_ns),
            actor=_cli_actor(),
        )
        assert st.payload_updates == {"blocking_task_ids": ()}
        final_step = st
        if st.status == "completed":
            break
        cur = dict(st.next_cursor)
        c_res = obl_store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=rec.key,
                tx_id=kernel.TxId(f"tx-m2-resume-{idx}"),
                next_state="WAITING" if st.status == "waiting" else "PENDING",
                next_phase=st.next_phase,
                next_cursor=st.next_cursor,
                next_due_at=None,
                payload_updates=st.payload_updates,
            ),
            actor=_cli_actor(),
        )
        assert c_res.status == "committed" and c_res.record is not None
        rec = c_res.record
    assert final_step is not None and final_step.status == "completed"


def test_m4a_m4c_gather_tombstoned_and_paused_group_target(tmp_path: Path) -> None:
    """M4a: tombstoned grouped Gather target clears slot without exhausting retries.
    M4c: paused group's Gather target has its overlay cleared authority-first (not orphaned).
    """
    from qqtools.plugins.qexp.project.gather import GatherStore

    root, store = _init_store(tmp_path)
    grp_a = kernel.GroupName("grp-m4-a")
    grp_b = kernel.GroupName("grp-m4-b")
    create_group(
        root,
        grp_a,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    create_group(
        root,
        grp_b,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    view = kernel.MachineView(machine_name=_M1, visible_gpus=(0, 1, 2, 3), reserved_gpus=())
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")

    # --- M4c: paused group's Gather target overlay is cleared authority-first ---
    t_target_paused = _submit_one(store, "000000000210", op_id="op-m4c-t", group_name=grp_a, gpus=2)
    t_comp_c = _submit_one(store, "000000000236", op_id="op-m4c-c", group_name=grp_b, gpus=1)
    arm_c = store.arm_gather(
        ArmGatherRequest(
            task_id=t_target_paused,
            machine_name=_M1,
            machine_view=view,
            group_gpu_usage=0,
            group_gpu_limit=2,
            authority_known=True,
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert arm_c.status == "armed"
    store.pause_group(grp_a, actor=_cli_actor())

    from qqtools.plugins.qexp.project.execution_claim import TaskUpsertedEvent
    from qqtools.plugins.qexp.project.layout import observation_shard_scope_key, ready_owner_scope_key
    from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore

    recorded_intents: list[tuple[kernel.ScopeKey, kernel.TxId]] = []
    orig_mark = ScopeFenceStore.mark_pending_pre_write

    def _spy_mark(self: ScopeFenceStore, touch: object, *, tx_id: kernel.TxId, **kwargs: object) -> object:
        recorded_intents.append((touch.scope_key, tx_id))  # type: ignore[attr-defined]
        return orig_mark(self, touch, tx_id=tx_id, **kwargs)  # type: ignore[arg-type]

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(ScopeFenceStore, "mark_pending_pre_write", _spy_mark)
    try:
        claim_c = store.commit_claim(
            CommitClaimRequest(
                task_id=t_comp_c,
                tx_id=kernel.TxId("tx-m4c-comp"),
                machine_name=_M1,
                acquisition_id=kernel.AcquisitionId("acq-m4c"),
                assigned_gpus=(0,),
                authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
                machine_view=view,
                group_gpu_usage=0,
                group_gpu_limit=2,
                updated_at=_T0,
            ),
            actor=agent,
        )
    finally:
        monkeypatch.undo()
    assert claim_c.status == "committed"
    # Machine slot must be IDLE AND target task's authoritative Gather overlay must be cleared!
    gathers = GatherStore(
        store.layout,
        project_id=store.reader.read_project_identity().project_id,
        storage=storage.DurableStore(),
        locks=store.locks,
    )
    assert gathers.read_gather_slot(_M1, ensure_durable=True).phase == "IDLE"
    target_after = store.reader.read_task(t_target_paused, ensure_durable=True)
    assert target_after is not None and target_after.scheduling.gather is None
    # M4c regression: target-release event tx_id must match the registered scope-fence intent
    # (both on target owner scope and shared observation shard when candidate & target collide).
    rel_events = [ev for ev in claim_c.events if isinstance(ev, TaskUpsertedEvent) and ev.task_id == t_target_paused]
    assert len(rel_events) == 1
    rel_tx_id = rel_events[0].tx_id
    assert rel_tx_id != claim_c.tx_id
    target_owner = ready_owner_scope_key(target_after.placement, group_name=target_after.group_name)
    target_obs = observation_shard_scope_key(t_target_paused)
    comp_obs = observation_shard_scope_key(t_comp_c)
    assert target_obs == comp_obs  # Confirm shared observation shard coverage
    assert (target_owner, rel_tx_id) in recorded_intents
    assert (target_obs, rel_tx_id) in recorded_intents
    assert (comp_obs, claim_c.tx_id) in recorded_intents

    # --- M4a: tombstoned grouped Gather target does not exhaust CAS retries ---
    store.resume_group(grp_a, actor=_cli_actor())
    t_target_tomb = _submit_one(store, "000000000212", op_id="op-m4a-t", group_name=grp_a, gpus=2)
    t_comp_a = _submit_one(store, "000000000213", op_id="op-m4a-c", group_name=grp_b, gpus=1)
    arm_a = store.arm_gather(
        ArmGatherRequest(
            task_id=t_target_tomb,
            machine_name=_M1,
            machine_view=view,
            group_gpu_usage=0,
            group_gpu_limit=2,
            authority_known=True,
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert arm_a.status == "armed"
    # Write a tombstone directly for the grouped Gather target while leaving the slot ACTIVE.
    tomb_path = store.layout.tombstone_file(t_target_tomb)
    tomb_path.parent.mkdir(parents=True, exist_ok=True)
    tomb_path.write_text('{"deleted": true}\n', encoding="utf-8")

    claim_a = store.commit_claim(
        CommitClaimRequest(
            task_id=t_comp_a,
            tx_id=kernel.TxId("tx-m4a-comp"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-m4a"),
            assigned_gpus=(1,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            machine_view=view,
            group_gpu_usage=1,
            group_gpu_limit=2,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim_a.status == "committed"
    assert gathers.read_gather_slot(_M1, ensure_durable=True).phase == "IDLE"


def test_m4b_check_gather_eligibility_existing_target_and_borrow_role(tmp_path: Path) -> None:
    """M4b: existing ACTIVE target requires exact Gather binding and primary worker role."""
    from qqtools.plugins.qexp.project.gather import GatherTargetRef, check_gather_eligibility

    root, store = _init_store(tmp_path)
    grp = kernel.GroupName("grp-m4b")
    create_group(
        root,
        grp,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=1),
            _M2.value: GroupWorkerEntry(state="active", scheduling_role="borrow", gpu_limit_gpus=2, state_epoch=1),
        },
        actor=_cli_actor(),
        store=store,
    )
    tid = _submit_one(store, "000000000220", op_id="op-m4b", group_name=grp, gpus=2)
    grp_agg = store.reader.read_group(grp, ensure_durable=True)
    task_agg = store.reader.read_task(tid, ensure_durable=True)
    assert grp_agg is not None and task_agg is not None

    fake_ref = GatherTargetRef(
        task_id=tid,
        gather_id=kernel.GatherId("gth-m4b-1"),
        generation=kernel.Generation(1),
        group_name=grp,
    )
    # Borrow worker must be rejected even for new Gather creation.
    ok_borrow, _ = check_gather_eligibility(task_agg, machine_name=_M2, group=grp_agg, allow_existing_target=None)
    assert not ok_borrow

    # Existing ACTIVE slot whose task overlay is missing (scheduling.gather is None) must be rejected.
    ok_missing_overlay, _ = check_gather_eligibility(
        task_agg,
        machine_name=_M1,
        group=grp_agg,
        allow_existing_target=fake_ref,
        require_existing_target=True,
    )
    assert not ok_missing_overlay

    # Arm gather -> exact matching target passes on primary, fails on borrow.
    view = kernel.MachineView(machine_name=_M1, visible_gpus=(0, 1), reserved_gpus=())
    arm = store.arm_gather(
        ArmGatherRequest(
            task_id=tid,
            machine_name=_M1,
            machine_view=view,
            group_gpu_usage=0,
            group_gpu_limit=2,
            authority_known=True,
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert arm.status == "armed" and arm.slot is not None and arm.slot.active_target is not None
    armed_task = store.reader.read_task(tid, ensure_durable=True)
    assert armed_task is not None
    ok_match, _ = check_gather_eligibility(
        armed_task,
        machine_name=_M1,
        group=grp_agg,
        allow_existing_target=arm.slot.active_target,
        require_existing_target=True,
    )
    assert ok_match


def test_s6_initial_lease_stores_conservative_bound(tmp_path: Path) -> None:
    """S6: initial claim's lease record stores conservative_bound matching claim.clock_evidence."""
    _root, store = _init_store(tmp_path)
    tid = _submit_one(store, "000000000230", op_id="op-s6")
    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    obs = kernel.ClockObservation(
        observation_id="obs-s6-1",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=_T0,
        monotonic_observed_at=100.0,
        boot_id=_BOOT,
        lower_error_seconds=-0.005,
        upper_error_seconds=0.005,
        max_drift_rate=0.001,
        provider_margin_seconds=0.002,
    )
    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-s6-claim"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-s6-1"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
            lease_ttl_seconds=120.0,
            updated_at=_T0 + timedelta(seconds=10),
        ),
        actor=agent,
    )
    assert claim_out.status == "committed"
    assert claim_out.active_claim is not None and claim_out.lease is not None
    assert claim_out.active_claim.clock_evidence is not None
    assert claim_out.lease.clock_error_bound_seconds == claim_out.active_claim.clock_evidence["bound_seconds"]
    assert claim_out.lease.clock_error_bound_seconds > obs.observed_bound_seconds


def test_s7_gather_competitor_prefers_machine_view_group_gpu_usage(tmp_path: Path) -> None:
    """S7: authoritative machine_view.group_gpu_usage takes precedence over explicit gather_target_group_gpu_usage."""
    root, store = _init_store(tmp_path)
    grp_a = kernel.GroupName("grp-s7-a")
    grp_b = kernel.GroupName("grp-s7-b")
    create_group(
        root,
        grp_a,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    create_group(
        root,
        grp_b,
        workers={
            _M1.value: GroupWorkerEntry(state="active", scheduling_role="primary", gpu_limit_gpus=2, state_epoch=1)
        },
        actor=_cli_actor(),
        store=store,
    )
    t_gather = _submit_one(store, "000000000240", op_id="op-s7-a", group_name=grp_a, gpus=2)
    t_comp = _submit_one(store, "000000000241", op_id="op-s7-b", group_name=grp_b, gpus=1)

    view = kernel.MachineView(
        machine_name=_M1,
        visible_gpus=(0, 1, 2, 3),
        reserved_gpus=(),
        group_gpu_usage={grp_a: 0},
    )
    arm_out = store.arm_gather(
        ArmGatherRequest(
            task_id=t_gather,
            machine_name=_M1,
            machine_view=view,
            group_gpu_usage=0,
            group_gpu_limit=2,
            authority_known=True,
        ),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert arm_out.status == "armed"

    agent = _agent_actor(_M1, runtime_id="1" * 64, gen="gen-0001")
    # machine_view says grp_a uses 0 GPUs (fits limit 2), so competitor should be blocked from taking
    # GPUs reserved for Gather even though stale explicit gather_target_group_gpu_usage says 2.
    claim_out = store.commit_claim(
        CommitClaimRequest(
            task_id=t_comp,
            tx_id=kernel.TxId("tx-s7-comp"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-s7"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
            machine_view=view,
            group_gpu_usage=0,
            group_gpu_limit=1,
            gather_target_group_gpu_usage=2,
            gather_target_group_name=grp_a.value,
            updated_at=_T0,
        ),
        actor=agent,
    )
    assert claim_out.status == "rejected"


def test_s8_clear_slot_for_released_task_wrapper_removed(tmp_path: Path) -> None:
    """S8: GatherStore exposes release_task_gather_binding directly without clear_slot_for_released_task wrapper."""
    from qqtools.plugins.qexp.project.gather import GatherStore

    assert not hasattr(GatherStore, "clear_slot_for_released_task")
    assert hasattr(GatherStore, "release_task_gather_binding")
