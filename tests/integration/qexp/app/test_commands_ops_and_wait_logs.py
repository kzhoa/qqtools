"""Integration tests for ``app.commands.{task_ops,group_ops,wait_logs}``."""

from __future__ import annotations

import io
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import _pkg, kernel, machine, project, storage
from qqtools.plugins.qexp.app.commands.context import save_last_pointer
from qqtools.plugins.qexp.app.commands.group_ops import (
    cancel_group,
    create_group,
    drain_group_worker,
    pause_group,
    remove_group_worker,
    resume_group,
    resume_group_worker,
    retry_group,
    set_group_config,
    set_group_worker,
    wake_group,
)
from qqtools.plugins.qexp.app.commands.models import OperationalError, UsageError
from qqtools.plugins.qexp.app.commands.task_ops import (
    CommandStoreOptions,
    cancel_tasks,
    collect_frozen_targets,
    edit_task_dependencies,
    gather_tasks,
    move_tasks,
    pause_tasks,
    resume_tasks,
    retry_tasks,
    set_task_placement,
    ungather_tasks,
)
from qqtools.plugins.qexp.app.commands.wait_logs import (
    read_task_log_tail_lines,
    stream_task_logs,
    wait_for_task,
    wait_for_tasks,
)
from qqtools.plugins.qexp.app.notifications import delivery as notif_delivery
from qqtools.plugins.qexp.app.notifications import store as notif_store
from qqtools.plugins.qexp.isolation import (
    BindingKey,
    EpochFenceStore,
    IsolationReasonCode,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OneShotIsolatedPort,
    OperationKind,
    PortEvent,
    PortRequest,
)
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest
from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput
from qqtools.plugins.qexp.projections.dependencies.index import read_task_depends_on_blob
from qqtools.plugins.qexp.projections.observation import ObservationIndex
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

_T0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = kernel.ProjectId("proj-w3cmd2-test")
_MACHINE = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_RUNTIME_ID = kernel.RuntimeId("d" * 64)
_REG_GEN = kernel.Incarnation("b" * 32)
_HOST_ID = kernel.HostId("host-gpu-01")
_BOOT_ID = kernel.BootId("12345678-1234-5678-1234-567812345678")


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        executor_epoch=kernel.Epoch(1),
        registration_generation=_REG_GEN,
    )


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy((seed * 0x01030507090B0D11 & ((1 << 64) - 1)).to_bytes(8, "big"))


def _rebuild_all_obs(store: project.ProjectStore, actor: kernel.VerifiedActor) -> None:
    obs_index = ObservationIndex(store.layout, storage=storage.DurableStore(), locks=store.locks, project_store=store)
    for idx in range(16):
        obs_index.rebuild_shard(f"{idx:02x}", actor=actor, updated_at=_T0 + timedelta(seconds=1))


def _clock(ts: datetime, obs_id: str = "obs-1") -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=ts,
        monotonic_observed_at=10.0,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[project.DomainEvent] = []

    def on_committed_events(self, events: tuple[project.DomainEvent, ...]) -> None:
        self.events.extend(events)


def _init_project(tmp_path: Path) -> tuple[Path, Path, project.ProjectStore, storage.DurableStore]:
    shared_root = tmp_path / "proj" / ".qexp"
    runtime_root = tmp_path / "runtime"
    durable = storage.DurableStore()
    store = project.ProjectStore(
        shared_root,
        storage=durable,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _T0 + timedelta(seconds=1),
    )
    store.initialize_project(actor=_cli_actor(), project_id=_PROJECT_ID, updated_at=_T0)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            shared_root=shared_root,
            host_id=_HOST_ID,
            registration_generation=_REG_GEN,
            now_utc=_T0,
        ),
        actor=_agent_actor(),
    )
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_B,
            runtime_id=kernel.RuntimeId("e" * 64),
            shared_root=shared_root,
            host_id=kernel.HostId("host-gpu-02"),
            registration_generation=kernel.Incarnation("c" * 32),
            now_utc=_T0,
        ),
        actor=kernel.VerifiedActor.for_principal(
            kernel.PrincipalKind.LIVE_AGENT,
            machine_name=_MACHINE_B,
            runtime_id=kernel.RuntimeId("e" * 64),
            executor_epoch=kernel.Epoch(1),
            registration_generation=kernel.Incarnation("c" * 32),
        ),
    )
    return shared_root, runtime_root, store, durable


def _submit(
    store: project.ProjectStore,
    tids: tuple[kernel.TaskId, ...],
    *,
    op_suffix: str,
    group: str | None = None,
    create_group_flag: bool = False,
    names: tuple[str, ...] | None = None,
    depends_on: tuple[kernel.TaskId, ...] = (),
    requested_gpus: int = 1,
) -> None:
    actor = _cli_actor()
    items = tuple(
        SubmissionItemInput(
            task_id=tid,
            name=(names[i] if names is not None else f"task-{i}"),
            command=("python3", "-c", "print('ok')"),
            working_directory="/tmp",
            requested_gpus=requested_gpus,
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
            depends_on_task_ids=depends_on,
        )
        for i, tid in enumerate(tids)
    )
    worker_delta = (
        {_MACHINE.value: {"scheduling_role": "primary"}, _MACHINE_B.value: {"scheduling_role": "primary"}}
        if create_group_flag
        else {}
    )
    prep = store.prepare_submission(
        project.SubmissionRequest(
            items=items,
            target_group=None if group is None else kernel.GroupName(group),
            create_group=create_group_flag,
            worker_delta=worker_delta,
            idempotency_key=f"idem-{op_suffix}",
            operation_id=kernel.OperationId(f"op-{op_suffix}"),
        ),
        actor=actor,
        updated_at=_T0,
    )
    res = store.continue_submission(
        prep.operation_id, kernel.ExpectedRevision(prep.prepared_rev), actor=actor, updated_at=_T0
    )
    assert res.status == "committed"
    sink = ProjectionSinkImpl(store, default_actor=actor, storage=storage.DurableStore(), locks=store.locks)
    sink.on_committed_events(res.events)
    _rebuild_all_obs(store, actor)


def _claim_task(
    store: project.ProjectStore,
    tid: kernel.TaskId,
    *,
    acq_suffix: str,
    start: bool = False,
) -> tuple[kernel.AttemptId, kernel.FencingToken]:
    task = store.reader.read_task(tid, ensure_durable=True)
    assert task is not None and task.rev is not None
    claim_at = _T0 + timedelta(seconds=1)
    acq_id = kernel.AcquisitionId(f"acq-{acq_suffix}")
    outcome = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId(f"tx-claim-{acq_suffix}"),
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock(claim_at, f"clk-{acq_suffix}"),
            lease_ttl_seconds=600.0,
            updated_at=claim_at,
            expected_task_rev=kernel.ExpectedRevision(task.rev),
        ),
        actor=_agent_actor(),
    )
    assert outcome.status == "committed" and outcome.active_claim is not None, outcome
    aid, ftok = outcome.active_claim.attempt_id, outcome.active_claim.fencing_token
    if start:
        launch_id = kernel.LaunchId(f"launch-{acq_suffix}")
        auth = store.authorize_launch(
            project.AuthorizeLaunchRequest(
                task_id=tid,
                tx_id=kernel.TxId(f"tx-auth-{acq_suffix}"),
                attempt_id=aid,
                fencing_token=ftok,
                machine_name=_MACHINE,
                acquisition_id=acq_id,
                launch_id=launch_id,
                launch_handoff_timeout_seconds=120.0,
                caller_clock=_clock(claim_at, f"clk-auth-{acq_suffix}"),
                updated_at=claim_at,
            ),
            actor=_agent_actor(),
        )
        assert auth.status == "authorized", auth
        pid = 40000 + (abs(hash(acq_suffix)) % 10000)
        claimant = kernel.LaunchClaimant(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            binding_gen=_REG_GEN,
            acquisition_id=acq_id,
            attempt_id=aid,
            fencing_token=ftok,
            launch_id=launch_id,
            runner_nonce=kernel.Nonce(f"{pid:032x}"),
            host_id=_HOST_ID,
            boot_id=_BOOT_ID,
            pid_ns=4026531836,
            wrapper_pid=pid,
            wrapper_start_ticks=pid * 10,
        )
        runner = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.RUNNER, machine_name=_MACHINE)
        assert (
            store.consume_launch(claimant, actor=runner, updated_at=claim_at).status
            is kernel.ConsumeLaunchStatus.FIRST_GRANTED
        )
        proc_id = kernel.ProcessIdentity(
            host_id=_HOST_ID,
            boot_id=_BOOT_ID,
            pid_ns=4026531836,
            wrapper_pid=pid,
            wrapper_start_ticks=pid * 10,
            process_group_id=pid,
            process_group_start_ticks=pid * 10,
        )
        synced = store.sync_running_attempt(
            project.SyncRunningRequest(
                task_id=tid,
                attempt_id=aid,
                fencing_token=ftok,
                process_identity=proc_id,
                launch_claimant=claimant,
                tx_id=kernel.TxId(f"tx-run-{acq_suffix}"),
                running_at=claim_at,
            ),
            actor=_agent_actor(),
        )
        assert synced.status == "committed", synced
    return aid, ftok


def _finish_task(
    store: project.ProjectStore,
    tid: kernel.TaskId,
    att_id: kernel.AttemptId,
    ftok: kernel.FencingToken,
    *,
    phase: str,
    exit_code: int = 0,
    tx_suffix: str,
) -> None:
    out = store.commit_terminal(
        CommitTerminalRequest(
            task_id=tid,
            attempt_id=att_id,
            fencing_token=ftok,
            terminal_phase=phase,  # type: ignore[arg-type]
            tx_id=kernel.TxId(f"tx-term-{tx_suffix}"),
            completed_at=_T0 + timedelta(seconds=5),
            exit_code=exit_code,
            reason=f"done_{phase}",
        ),
        actor=_agent_actor(),
    )
    assert out.status == "committed"


# ---------------------------------------------------------------------------
# 1. task_ops tests
# ---------------------------------------------------------------------------


def test_task_ops_collect_cancel_drift_and_notification_sink(tmp_path: Path) -> None:
    shared_root, runtime_root, store, durable = _init_project(tmp_path)
    t1, t2 = _tid(101), _tid(102)
    _submit(store, (t1, t2), op_suffix="ops1", names=("alpha", "beta"))
    save_last_pointer(runtime_root, _PROJECT_ID, t2, storage=durable)

    frozen_exact = collect_frozen_targets(shared_root, (t1.value,), runtime_root=runtime_root, project_id=_PROJECT_ID)
    assert len(frozen_exact) == 1 and frozen_exact[0].task_id == t1 and frozen_exact[0].phase == "queued"

    frozen_last = collect_frozen_targets(shared_root, ("@last",), runtime_root=runtime_root, project_id=_PROJECT_ID)
    assert len(frozen_last) == 1 and frozen_last[0].task_id == t2

    frozen_prefix = collect_frozen_targets(
        shared_root, (t1.value[:10],), runtime_root=runtime_root, project_id=_PROJECT_ID
    )
    assert len(frozen_prefix) == 1 and frozen_prefix[0].task_id == t1

    frozen_queued = collect_frozen_targets(shared_root, ("@queued",), runtime_root=runtime_root, project_id=_PROJECT_ID)
    assert {item.task_id for item in frozen_queued} == {t1, t2}

    # Cancel t1 via CompositeProjectionSink hook and verify entered_terminal event fires.
    rec_sink = _RecordingSink()
    res = cancel_tasks(
        shared_root,
        frozen_exact,
        options=CommandStoreOptions(
            actor=_cli_actor(),
            runtime_root=runtime_root,
            projection_sink=rec_sink,
            require_class_a_for_multiwriter=False,
        ),
    )
    assert res.applied_count == 1 and res.failed_count == 0
    assert any(isinstance(ev, project.TaskUpsertedEvent) and ev.entered_terminal for ev in rec_sink.events)

    # Concurrent state drift: t1 was frozen as queued, now it is cancelled -> conflict without crashing.
    drift_res = cancel_tasks(shared_root, (frozen_exact[0], frozen_last[0]), actor=_cli_actor(), store=store)
    assert drift_res.conflict_count == 1
    assert drift_res.applied_count == 1
    by_id = {item.task_id: item for item in drift_res.items}
    assert by_id[t1].status == "conflict"
    assert by_id[t2].status == "applied"


def test_task_ops_supersede_retry_activation_warning_and_queue_controls(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _durable = _init_project(tmp_path)
    t_sup, t_fail, t_q1, t_q2 = _tid(201), _tid(202), _tid(203), _tid(204)
    _submit(store, (t_sup, t_fail, t_q1, t_q2), op_suffix="ops2")

    # Supersede active attempt on t_sup.
    _claim_task(store, t_sup, acq_suffix="sup", start=True)
    sup_res = cancel_tasks(shared_root, (t_sup,), supersede_attempt=True, actor=_agent_actor(), store=store)
    assert sup_res.applied_count == 1, sup_res
    assert store.reader.read_task(t_sup, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]

    # Retry failed task; activation failure must NOT fail the committed retry.
    att_f, ftok_f = _claim_task(store, t_fail, acq_suffix="fail")
    _finish_task(store, t_fail, att_f, ftok_f, phase="failed", exit_code=2, tx_suffix="fail")
    activated_roots: list[Path] = []
    retry_ok = retry_tasks(
        shared_root,
        (t_fail,),
        runtime_root=runtime_root,
        activate=True,
        activate_cb=lambda rt: activated_roots.append(rt),
        actor=_cli_actor(),
        store=store,
    )
    assert retry_ok.applied_count == 1 and activated_roots == [runtime_root]
    assert store.reader.read_task(t_fail, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]

    # Retry again after failing again, with failing activation callback -> still applied + warning!
    att_f2, ftok_f2 = _claim_task(store, t_fail, acq_suffix="fail2")
    _finish_task(store, t_fail, att_f2, ftok_f2, phase="failed", exit_code=3, tx_suffix="fail2")

    def _boom(_rt: Path) -> None:
        raise RuntimeError("agent unavailable")

    retry_warn = retry_tasks(
        shared_root,
        (t_fail,),
        runtime_root=runtime_root,
        activate=True,
        activate_cb=_boom,
        actor=_cli_actor(),
        store=store,
    )
    assert retry_warn.applied_count == 1
    assert "activation failed" in retry_warn.summary
    assert store.reader.read_task(t_fail, ensure_durable=True).phase == "queued"  # type: ignore[union-attr]

    # Move, pause, resume, placement.
    assert move_tasks(shared_root, (t_q2,), position="front", actor=_cli_actor(), store=store).applied_count == 1
    assert pause_tasks(shared_root, (t_q1,), actor=_cli_actor(), store=store).applied_count == 1
    assert store.reader.read_task(t_q1, ensure_durable=True).scheduling.paused is True  # type: ignore[union-attr]
    res_resume = resume_tasks(
        shared_root,
        (t_q1,),
        runtime_root=runtime_root,
        activate=True,
        activate_cb=lambda rt: activated_roots.append(rt),
        actor=_cli_actor(),
        store=store,
    )
    assert res_resume.applied_count == 1 and len(activated_roots) == 2
    assert store.reader.read_task(t_q1, ensure_durable=True).scheduling.paused is False  # type: ignore[union-attr]

    placement_res = set_task_placement(
        shared_root,
        t_q1,
        kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_B,)),
        actor=_cli_actor(),
        store=store,
    )
    assert placement_res.applied_count == 1
    assert store.reader.read_task(t_q1, ensure_durable=True).placement.machines == (_MACHINE_B,)  # type: ignore[union-attr]


def test_task_ops_gather_dry_run_and_dependencies_cycle_rejection(tmp_path: Path) -> None:
    shared_root, _runtime_root, store, _durable = _init_project(tmp_path)
    t_a, t_b = _tid(301), _tid(302)
    _submit(store, (t_a, t_b), op_suffix="ops3", requested_gpus=2)

    # Strictly zero writes under process-wide read_only_guard when dry_run=True!
    with storage.read_only_guard("test_dry_run", process_wide=True):
        gd = gather_tasks(shared_root, (t_a,), machine_name=_MACHINE, dry_run=True)
        ud = ungather_tasks(shared_root, (t_a,), dry_run=True)
    assert gd.skipped_count == 1 and gd.items[0].details["dry_run"] is True
    assert ud.skipped_count == 1 and ud.items[0].details["dry_run"] is True
    assert store.reader.read_gather_slot(_MACHINE, ensure_durable=True).phase == "IDLE"

    # Real gather and ungather.
    g_ok = gather_tasks(shared_root, (t_a,), machine_name=_MACHINE, actor=_cli_actor(), store=store)
    assert g_ok.applied_count == 1
    assert store.reader.read_gather_slot(_MACHINE, ensure_durable=True).phase == "ACTIVE"
    u_ok = ungather_tasks(shared_root, (t_a,), actor=_cli_actor(), store=store)
    assert u_ok.applied_count == 1
    assert store.reader.read_gather_slot(_MACHINE, ensure_durable=True).phase == "IDLE"

    # Dependency edit: add, replace, remove, and cycle rejection from L1.
    edit_task_dependencies(shared_root, t_b, (t_a,), mode="add", actor=_cli_actor(), store=store)
    assert read_task_depends_on_blob(store.reader.read_task(t_b, ensure_durable=True), store.reader) == (t_a,)  # type: ignore[arg-type]

    with pytest.raises(OperationalError) as exc_info:
        edit_task_dependencies(shared_root, t_a, (t_b,), mode="add", actor=_cli_actor(), store=store)
    assert exc_info.value.code == "dependency_cycle"

    edit_task_dependencies(shared_root, t_b, (), mode="replace", actor=_cli_actor(), store=store)
    assert read_task_depends_on_blob(store.reader.read_task(t_b, ensure_durable=True), store.reader) == ()  # type: ignore[arg-type]
    edit_task_dependencies(shared_root, t_b, (t_a,), mode="add", actor=_cli_actor(), store=store)
    edit_task_dependencies(shared_root, t_b, (t_a,), mode="remove", actor=_cli_actor(), store=store)
    assert read_task_depends_on_blob(store.reader.read_task(t_b, ensure_durable=True), store.reader) == ()  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. group_ops tests
# ---------------------------------------------------------------------------


def test_group_ops_lifecycle_and_workers(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _durable = _init_project(tmp_path)
    grp_empty = "empty-grp"
    created = create_group(
        shared_root,
        grp_empty,
        workers={_MACHINE.value: {"role": "primary", "gpu_limit_gpus": 2}},
        actor=_cli_actor(),
        store=store,
    )
    assert created.name.value == grp_empty and created.dispatch_state == "active"

    configured = set_group_config(
        shared_root, grp_empty, live_progress_mode="disabled", actor=_cli_actor(), store=store
    )
    assert configured.observation_policy.live_progress_mode == "disabled"

    paused = pause_group(shared_root, grp_empty, actor=_cli_actor(), store=store)
    assert paused.dispatch_state == "paused"

    wakes: list[Path] = []
    resumed = resume_group(
        shared_root,
        grp_empty,
        runtime_root=runtime_root,
        activate=True,
        activate_cb=lambda rt: wakes.append(rt),
        actor=_cli_actor(),
        store=store,
    )
    assert resumed.dispatch_state == "active" and wakes == [runtime_root]

    wake = wake_group(shared_root, grp_empty, runtime_root=runtime_root, activate_cb=lambda rt: wakes.append(rt))
    assert wake.activated is True and len(wakes) == 2

    # Worker lifecycle: add gpu-02, drain, remove (transition to removing), resume back to active, remove + purge.
    added = set_group_worker(
        shared_root, grp_empty, _MACHINE_B, role="borrow", gpu_limit_gpus=1, actor=_cli_actor(), store=store
    )
    assert added.worker_set[_MACHINE_B.value].scheduling_role == "borrow"

    drained = drain_group_worker(shared_root, grp_empty, _MACHINE_B, actor=_cli_actor(), store=store)
    assert drained.group.worker_set[_MACHINE_B.value].state == "draining"

    removed = remove_group_worker(shared_root, grp_empty, _MACHINE_B, purge=False, actor=_cli_actor(), store=store)
    assert removed.worker_set[_MACHINE_B.value].state == "removing"

    reactivated = resume_group_worker(shared_root, grp_empty, _MACHINE_B, actor=_cli_actor(), store=store)
    assert reactivated.worker_set[_MACHINE_B.value].state == "active"

    purged = remove_group_worker(shared_root, grp_empty, _MACHINE_B, purge=True, actor=_cli_actor(), store=store)
    assert _MACHINE_B.value not in purged.worker_set

    # Group cancel + retry on real group with submitted tasks.
    g2 = "work-grp"
    t1, t2 = _tid(401), _tid(402)
    _submit(store, (t1, t2), op_suffix="grpwork", group=g2, create_group_flag=True)
    rec_sink = _RecordingSink()
    gc = cancel_group(
        shared_root,
        g2,
        terminate_running=True,
        options=CommandStoreOptions(
            actor=_cli_actor(),
            runtime_root=runtime_root,
            projection_sink=rec_sink,
            require_class_a_for_multiwriter=False,
        ),
    )
    assert gc.failed_count == 0 and gc.requested_count == 2
    assert store.reader.read_task(t1, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert store.reader.read_task(t2, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert any(isinstance(ev, project.TaskUpsertedEvent) and ev.entered_terminal for ev in rec_sink.events)

    _rebuild_all_obs(store, _cli_actor())
    gr = retry_group(
        shared_root,
        g2,
        activate=True,
        activate_cb=lambda rt: wakes.append(rt),
        options=CommandStoreOptions(
            actor=_cli_actor(),
            runtime_root=runtime_root,
            require_class_a_for_multiwriter=False,
        ),
    )
    assert gr.applied_count == 0
    assert store.reader.read_task(t1, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]
    assert store.reader.read_task(t2, ensure_durable=True).phase == "cancelled"  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# 3. wait_logs tests
# ---------------------------------------------------------------------------


def test_wait_for_task_and_multi_wait_direct_and_isolated(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _durable = _init_project(tmp_path)
    t1, t2 = _tid(501), _tid(502)
    _submit(store, (t1, t2), op_suffix="wait1", group="wait-grp", create_group_flag=True)
    att1, ftok1 = _claim_task(store, t1, acq_suffix="w1")
    _finish_task(store, t1, att1, ftok1, phase="succeeded", exit_code=0, tx_suffix="w1")
    _rebuild_all_obs(store, _cli_actor())

    res_single = wait_for_task(t1, shared_root=shared_root, use_isolation=False)
    assert res_single.terminal is True and res_single.phase == "succeeded"

    res_any = wait_for_tasks((), shared_root=shared_root, group="wait-grp", mode="any", use_isolation=False)
    assert res_any.succeeded_count == 1 and res_any.pending_count == 1 and res_any.timed_out is False

    # Injected OneShotIsolatedPort double simulating a hung NFS timeout.
    calls: list[tuple[Any, float]] = []

    class _HangingPort:
        def execute(self, req: Any, *, timeout_seconds: float) -> PortEvent[Any]:
            calls.append((req, timeout_seconds))
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=kernel.Epoch(1),
                registry_revision=req.registry_revision,
                authority_status=kernel.AuthorityStatus.CURRENT,
                effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                reason=IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(),
                payload=None,
                worker_slot=None,
                latency_ms=10.0,
            )

    t0 = time.monotonic()
    timed_out = wait_for_task(
        t2,
        shared_root=shared_root,
        runtime_root=runtime_root,
        timeout_seconds=0.25,
        isolated_port=_HangingPort(),
    )
    assert time.monotonic() - t0 < 2.0
    assert timed_out.timed_out is True and timed_out.terminal is False and timed_out.phase == "timeout"
    assert timed_out.coverage is not None and timed_out.coverage.reason == kernel.ReasonRef("isolation", "timeout")
    assert len(calls) == 1
    assert calls[0][0].operation_kind is OperationKind.OBSERVE_SCOPE_STATE
    assert calls[0][0].delegator_principal is kernel.PrincipalKind.CLI
    assert 0.0 < calls[0][1] <= 0.25

    # Injected OneShotIsolatedPort double returning settled payload.
    class _SettledPort:
        def execute(self, req: Any, *, timeout_seconds: float) -> PortEvent[Any]:
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=kernel.Epoch(1),
                registry_revision=req.registry_revision,
                authority_status=kernel.AuthorityStatus.CURRENT,
                effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind="attempt",
                    verdict=kernel.ProofVerdict.VERIFIED,
                    summary_entries={"task_id": t1.value, "task_phase": "succeeded", "shared_settled": "true"},
                ),
                worker_slot=None,
                latency_ms=2.0,
            )

    ok_iso = wait_for_task(
        t1, shared_root=shared_root, runtime_root=runtime_root, timeout_seconds=1.0, isolated_port=_SettledPort()
    )
    assert ok_iso.terminal is True and ok_iso.phase == "succeeded" and ok_iso.timed_out is False


def test_wait_for_task_real_oneshot_worker(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _durable = _init_project(tmp_path)
    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    paths.root.mkdir(parents=True, exist_ok=True)
    ident = machine.MachineIdentity(paths).load_or_initialize()
    EpochFenceStore(runtime_root).publish(kernel.Epoch(1), active=True)
    reg = machine.ProjectRegistry(paths)
    reg.upsert_binding(
        machine.ProjectBinding(
            project_id=_PROJECT_ID,
            shared_root=str(shared_root),
            machine_name=_MACHINE,
            enabled=True,
            binding_generation=_REG_GEN,
            runtime_id=ident.runtime_id,
            runtime_root=str(paths.root),
        )
    )
    t1 = _tid(601)
    _submit(store, (t1,), op_suffix="realiso")
    att1, ftok1 = _claim_task(store, t1, acq_suffix="ri1")
    _finish_task(store, t1, att1, ftok1, phase="succeeded", exit_code=0, tx_suffix="ri1")

    res = wait_for_task(
        t1,
        shared_root=shared_root,
        runtime_root=runtime_root,
        timeout_seconds=10.0,
        use_isolation=True,
        runtime_id=_RUNTIME_ID,
        worker_module=_pkg.module_path("entry.worker"),
        allow_volatile_for_test=True,
    )
    assert res.terminal is True and res.phase == "succeeded" and res.timed_out is False


def test_stream_task_logs_raw_bytes_and_follow_to_terminal(tmp_path: Path) -> None:
    shared_root, _runtime_root, store, _durable = _init_project(tmp_path)
    t1 = _tid(701)
    _submit(store, (t1,), op_suffix="logs1")
    att1, ftok1 = _claim_task(store, t1, acq_suffix="lg1")
    log_path = store.layout.logs_dir / t1.value / f"{att1.value}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    part1 = b"\xff\xfe\x00\x80first-chunk\n"
    part2 = b"\x81\xfe-final-chunk\n"
    log_path.write_bytes(part1)

    # Finite raw byte fidelity check (zero UTF-8 decode corruption!).
    stdout_buf = io.BytesIO()
    stderr_buf = io.StringIO()
    n = stream_task_logs(t1, shared_root=shared_root, stdout_stream=stdout_buf, stderr_stream=stderr_buf)
    assert n == len(part1)
    assert stdout_buf.getvalue() == part1
    assert stderr_buf.getvalue() == ""

    # Missing log file diagnostic strictly on stderr, 0 bytes on stdout.
    t_empty = _tid(702)
    _submit(store, (t_empty,), op_suffix="logs2")
    _claim_task(store, t_empty, acq_suffix="lg2")
    out2, err2 = io.BytesIO(), io.StringIO()
    assert stream_task_logs(t_empty, shared_root=shared_root, stdout_stream=out2, stderr_stream=err2) == 0
    assert out2.getvalue() == b""
    assert "log_not_found" in err2.getvalue()

    # Raw-byte --tail preserves non-UTF-8 bytes verbatim across expanding disjoint chunks.
    t_tail = _tid(703)
    _submit(store, (t_tail,), op_suffix="logs3")
    att_tail, _ = _claim_task(store, t_tail, acq_suffix="lg3")
    tail_path = store.layout.logs_dir / t_tail.value / f"{att_tail.value}.log"
    tail_path.parent.mkdir(parents=True, exist_ok=True)
    raw_lines = [b"hdr-" + b"a" * 80 + b"\n", b"\xff\xfe-mid-" + b"b" * 70 + b"\n", b"\x80\x81-last\n"]
    tail_path.write_bytes(b"".join(raw_lines))
    tail_out, tail_total = read_task_log_tail_lines(t_tail, 2, shared_root=shared_root, initial_chunk_bytes=32)
    assert tail_total == sum(len(x) for x in raw_lines)
    assert tail_out == b"".join(raw_lines[-2:])

    # Follow mode drains appended raw bytes and exits once task hits terminal + EOF.
    def _append_and_finish() -> None:
        time.sleep(0.08)
        with log_path.open("ab") as fh:
            fh.write(part2)
        _finish_task(store, t1, att1, ftok1, phase="succeeded", exit_code=0, tx_suffix="lg1")

    writer = threading.Thread(target=_append_and_finish, daemon=True)
    writer.start()
    out_f, err_f = io.BytesIO(), io.StringIO()
    total = stream_task_logs(
        t1,
        shared_root=shared_root,
        stdout_stream=out_f,
        stderr_stream=err_f,
        follow=True,
        poll_interval_seconds=0.02,
        max_follow_seconds=5.0,
    )
    writer.join(timeout=5.0)
    assert total == len(part1) + len(part2)
    assert out_f.getvalue() == part1 + part2
    assert err_f.getvalue() == ""


# ---------------------------------------------------------------------------
# 4. Codex Astra R1 regression tests (#102)
# ---------------------------------------------------------------------------


def test_r1_timed_wait_fail_closed_and_unresponsive_oneshot_deadline(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _durable = _init_project(tmp_path)
    t1 = _tid(801)
    _submit(store, (t1,), op_suffix="r1iso", group="iso-grp", create_group_flag=True)

    # P0 #1: Timed wait must fail closed without isolation; timed group wait routes through isolated worker.
    with pytest.raises(UsageError) as exc1:
        wait_for_task(t1, shared_root=shared_root, timeout_seconds=0.5, use_isolation=False)
    assert exc1.value.code == "isolation_required"
    with pytest.raises(UsageError) as exc2:
        wait_for_task(t1, shared_root=shared_root, timeout_seconds=0.5, runtime_root=None)
    assert exc2.value.code == "isolation_required"
    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    paths.root.mkdir(parents=True, exist_ok=True)
    ident = machine.MachineIdentity(paths).load_or_initialize()
    EpochFenceStore(runtime_root).publish(kernel.Epoch(1), active=True)
    machine.ProjectRegistry(paths).upsert_binding(
        machine.ProjectBinding(
            project_id=_PROJECT_ID,
            shared_root=str(shared_root),
            machine_name=_MACHINE,
            enabled=True,
            binding_generation=_REG_GEN,
            runtime_id=ident.runtime_id,
            runtime_root=str(paths.root),
        )
    )
    grp_res = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=runtime_root,
        group="iso-grp",
        timeout_seconds=1.5,
        allow_volatile_for_test=True,
    )
    assert grp_res.results and (grp_res.timed_out is True or grp_res.results[0].phase == "unverified")

    # P1 #9: Real unresponsive child subprocess honors single absolute deadline (no double 150ms reap).
    import sys

    port = OneShotIsolatedPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        worker_command_builder=lambda _rt, _fd: (sys.executable, "-c", "import time; time.sleep(5)"),
    )
    req = PortRequest(
        request_id=kernel.RequestId("req-hang-1"),
        tx_id=kernel.TxId("tx-hang-1"),
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=BindingKey(_RUNTIME_ID, _PROJECT_ID, _REG_GEN),
        canonical_shared_root=str(shared_root),
        registry_revision=kernel.Revision(1),
        delegator_principal=kernel.PrincipalKind.CLI,
        actor_capabilities=kernel.PrincipalCapabilities.OBSERVE,
        binding_enabled=True,
        source_revisions={},
        payload=ObserveScopeStateRequestPayload(scope_kind="attempt", task_id=t1),
    )
    t0 = time.monotonic()
    ev = port.execute(req, timeout_seconds=0.2)
    elapsed = time.monotonic() - t0
    assert ev.reason == IsolationReasonCode.ONESHOT_TIMEOUT.to_ref()
    assert elapsed < 0.35, f"oneshot timeout overran single deadline: {elapsed:.3f}s"


def test_r1_atomic_l1_expected_rev_and_gather_dry_run_eligibility(tmp_path: Path) -> None:
    shared_root, _runtime_root, store, _durable = _init_project(tmp_path)
    t1, t2 = _tid(811), _tid(812)
    _submit(store, (t1, t2), op_suffix="r1cas", requested_gpus=2)
    snap1 = store.reader.read_task(t1, ensure_durable=True)
    assert snap1 is not None and snap1.rev is not None
    stale_rev = kernel.ExpectedRevision(kernel.Revision(snap1.rev.value + 99))

    # P0 #2: L1 rejects stale expected_rev atomically under lock.
    with pytest.raises(kernel.ConflictError):
        store.cancel_task(t1, terminate_running=False, actor=_cli_actor(), expected_rev=stale_rev)
    with pytest.raises(kernel.ConflictError):
        store.retry_task(t1, actor=_cli_actor(), expected_rev=stale_rev)
    mv = store.move_tasks((t1,), position="front", actor=_cli_actor(), expected_revs={t1: stale_rev})
    assert mv.items[0].status == "rejected" and mv.items[0].detail == "concurrent_state_drift"
    pz = store.pause_tasks((t1,), actor=_cli_actor(), expected_revs={t1: stale_rev})
    assert pz.items[0].status == "rejected" and pz.items[0].detail == "concurrent_state_drift"
    pl = store.set_task_placement(
        t1,
        kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_B,)),
        actor=_cli_actor(),
        expected_rev=stale_rev,
    )
    assert pl.items[0].status == "rejected" and pl.items[0].detail == "concurrent_state_drift"
    ag = store.arm_gather(
        project.ArmGatherRequest(machine_name=_MACHINE, task_id=t1, expected_rev=stale_rev), actor=_cli_actor()
    )
    assert ag.status == "conflict"
    ug = store.ungather(t1, actor=_cli_actor(), expected_rev=stale_rev)
    assert ug.status == "conflict"

    # P2 #11: Dry-run gather rejects ineligible paused task using L1 rules.
    assert pause_tasks(shared_root, (t2,), actor=_cli_actor(), store=store).applied_count == 1
    with storage.read_only_guard("test_gather_dry_run_ineligible", process_wide=True):
        gd = gather_tasks(shared_root, (t2,), machine_name=_MACHINE, dry_run=True)
    assert gd.failed_count == 1 and gd.items[0].details["eligible"] is False
    # Occupied slot conflict & ungather stale-rev conflict mapping.
    assert gather_tasks(shared_root, (t1,), machine_name=_MACHINE, actor=_cli_actor(), store=store).applied_count == 1
    assert resume_tasks(shared_root, (t2,), activate=False, actor=_cli_actor(), store=store).applied_count == 1
    with storage.read_only_guard("test_gather_dry_run_occupied", process_wide=True):
        gd_occ = gather_tasks(shared_root, (t2,), machine_name=_MACHINE, dry_run=True)
    assert gd_occ.conflict_count == 1 and gd_occ.items[0].reason == kernel.ReasonRef("gather", "slot_occupied")
    ug_stale = ungather_tasks(shared_root, (t1,), actor=_cli_actor(), store=store)
    assert ug_stale.applied_count == 1
    from qqtools.plugins.qexp.app.commands.models import FrozenTaskTarget

    stale_frozen = FrozenTaskTarget(t1, stale_rev, "queued")
    ug_conf = ungather_tasks(shared_root, (stale_frozen,), actor=_cli_actor(), store=store)
    assert ug_conf.conflict_count == 1 and ug_conf.items[0].status == "conflict"


def test_r1_activation_outcome_dep_graph_rev_and_short_write_logs(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _durable = _init_project(tmp_path)
    t_f, t_a, t_b = _tid(821), _tid(822), _tid(823)
    _submit(store, (t_f, t_a, t_b), op_suffix="r1act")
    att_f, ftok_f = _claim_task(store, t_f, acq_suffix="r1f")
    _finish_task(store, t_f, att_f, ftok_f, phase="failed", exit_code=1, tx_suffix="r1f")

    # P1 #5: ActivationResult(outcome="failed") records warning without failing committed retry.
    class _FailedActivation:
        outcome = "failed"
        error = "daemon refused start"

    ret = retry_tasks(
        shared_root,
        (t_f,),
        runtime_root=runtime_root,
        activate=True,
        activate_cb=lambda _rt: _FailedActivation(),
        actor=_cli_actor(),
        store=store,
    )
    assert ret.applied_count == 1
    assert "outcome=failed" in ret.summary

    # P1 #6: Stale expected_graph_rev is rejected via L1 CAS conflict.
    edit_task_dependencies(shared_root, t_b, (t_a,), mode="add", actor=_cli_actor(), store=store)
    with pytest.raises(OperationalError) as exc_dep:
        edit_task_dependencies(
            shared_root,
            t_b,
            (),
            mode="replace",
            expected_graph_rev=kernel.ExpectedRevision(kernel.Revision(0)),
            actor=_cli_actor(),
            store=store,
        )
    assert exc_dep.value.code == "dependency_cas_conflict"

    # P2 #12: Short-writing stdout sink loops until all raw bytes are delivered verbatim.
    log_path = store.layout.logs_dir / t_f.value / f"{att_f.value}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    raw = b"\xff\x00hello-short-write\xfe\x80\n"
    log_path.write_bytes(raw)

    class _ShortWriter:
        def __init__(self) -> None:
            self.chunks: list[bytes] = []

        def write(self, data: memoryview | bytes) -> int:
            chunk = bytes(data[:3])
            self.chunks.append(chunk)
            return len(chunk)

        def flush(self) -> None:
            return None

    sw = _ShortWriter()
    written = stream_task_logs(t_f, shared_root=shared_root, attempt_id=att_f, stdout_stream=sw)
    assert written == len(raw)
    assert b"".join(sw.chunks) == raw

    class _NoneWriter:
        def write(self, _data: memoryview | bytes) -> None:
            return None

    with pytest.raises(OperationalError) as exc_sw:
        stream_task_logs(t_f, shared_root=shared_root, attempt_id=att_f, stdout_stream=_NoneWriter())
    assert exc_sw.value.code == "stdout_short_write"


def test_r1_multistep_group_cancel_pagination_and_worker_guards(tmp_path: Path) -> None:
    shared_root, runtime_root, store, _durable = _init_project(tmp_path)
    g_multi = "multi-step-grp"
    t1, t2, t3 = _tid(831), _tid(832), _tid(833)
    _submit(store, (t1, t2, t3), op_suffix="r1ms", group=g_multi, create_group_flag=True)

    # P1 #7: Paginated group wait with scan_limit=1 exhausts all pages.
    att_m1, ftok_m1 = _claim_task(store, t1, acq_suffix="r1mw")
    _finish_task(store, t1, att_m1, ftok_m1, phase="succeeded", exit_code=0, tx_suffix="r1mw")
    _rebuild_all_obs(store, _cli_actor())
    mw = wait_for_tasks((), shared_root=shared_root, group=g_multi, mode="any", use_isolation=False, scan_limit=1)
    assert len(mw.results) == 3 and mw.succeeded_count == 1 and mw.pending_count == 2

    # P1 #3 & P2 #10: Multi-step group cancel with max_steps=1 reports incomplete progress honestly.
    partial = cancel_group(
        shared_root, g_multi, terminate_running=True, max_steps=1, budget_items=1, actor=_cli_actor(), store=store
    )
    assert partial.applied_count == 0 and "incomplete" in partial.summary

    # Completing group cancel through a second group with budget_items=1 drives >1 step durably.
    g_full = "full-step-grp"
    f1, f2, f3 = _tid(841), _tid(842), _tid(843)
    _submit(store, (f1, f2, f3), op_suffix="r1fs", group=g_full, create_group_flag=True)
    rec_sink = _RecordingSink()
    full_c = cancel_group(
        shared_root,
        g_full,
        terminate_running=True,
        budget_items=1,
        options=CommandStoreOptions(
            actor=_cli_actor(),
            runtime_root=runtime_root,
            projection_sink=rec_sink,
            require_class_a_for_multiwriter=False,
        ),
    )
    assert full_c.failed_count == 0 and full_c.applied_count == 3
    assert "steps=" in full_c.summary
    assert all(store.reader.read_task(t, ensure_durable=True).phase == "cancelled" for t in (f1, f2, f3))  # type: ignore[union-attr]

    # CLI #10: retry_group selects ONLY failed tasks (cancelled tasks are not retried).
    _rebuild_all_obs(store, _cli_actor())
    rg = retry_group(
        shared_root,
        g_full,
        activate=False,
        scan_limit=1,
        options=CommandStoreOptions(
            actor=_cli_actor(), runtime_root=runtime_root, require_class_a_for_multiwriter=False
        ),
    )
    assert rg.applied_count == 0
    assert all(store.reader.read_task(t, ensure_durable=True).phase == "cancelled" for t in (f1, f2, f3))  # type: ignore[union-attr]

    # P1 #8: resume_group_worker rejects draining; remove_group_worker(purge=True) refuses incomplete removal.
    drain_group_worker(shared_root, g_full, _MACHINE_B, actor=_cli_actor(), store=store)
    with pytest.raises(OperationalError) as exc_dr:
        resume_group_worker(shared_root, g_full, _MACHINE_B, actor=_cli_actor(), store=store)
    assert exc_dr.value.code == "worker_draining"
    with pytest.raises(OperationalError) as exc_pg:
        remove_group_worker(shared_root, g_full, _MACHINE_B, purge=True, max_steps=0, actor=_cli_actor(), store=store)
    assert exc_pg.value.code == "worker_removal_pending"


def test_r1_real_notification_event_sink_post_lock_delivery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shared_root, runtime_root, store, durable = _init_project(tmp_path)
    t1 = _tid(851)
    _submit(store, (t1,), op_suffix="r1notif")

    # Configure local notification policy pointing at a controlled notifier double.
    runtime_root.mkdir(parents=True, exist_ok=True)
    webhook_url = "https://open.feishu.cn/open-apis/bot/v2/hook/test-w3cmd2"
    cred_id = notif_store.stage_webhook(runtime_root, webhook_url, store=durable)
    notif_store.replace_policy(
        runtime_root,
        "global",
        0,
        {
            "enabled": True,
            "events": "all",
            "timeout_seconds": 2.0,
            "destination": {
                "provider": "feishu",
                "source": "private_file",
                "credential_id": cred_id,
                "signing": "unsigned",
            },
        },
        store=durable,
    )
    sent_events: list[Any] = []

    class _FakeNotifier:
        def send(self, ev: Any, *, webhook: str, secret: str | None, timeout_seconds: float) -> dict[str, Any]:
            storage.locks.assert_lock_stack_empty()
            sent_events.append((ev.task_id, ev.phase, webhook))
            return {"http_status": 200}

    monkeypatch.setitem(notif_delivery.REGISTRY, "feishu", _FakeNotifier())

    frozen = collect_frozen_targets(shared_root, (t1.value,), runtime_root=runtime_root, project_id=_PROJECT_ID)
    res = cancel_tasks(
        shared_root,
        frozen,
        options=CommandStoreOptions(
            actor=_cli_actor(),
            runtime_root=runtime_root,
            project_id=_PROJECT_ID,
            require_class_a_for_multiwriter=False,
        ),
    )
    assert res.applied_count == 1
    assert sent_events == [(t1.value, "cancelled", webhook_url)]


def _setup_real_isolated_group_project(
    tmp_path: Path,
) -> tuple[Path, Path, project.ProjectStore, ObservationIndex]:
    shared_root, runtime_root, store, durable = _init_project(tmp_path)
    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=True)
    paths.root.mkdir(parents=True, exist_ok=True)
    ident = machine.MachineIdentity(paths).load_or_initialize()
    EpochFenceStore(runtime_root).publish(kernel.Epoch(1), active=True)
    reg = machine.ProjectRegistry(paths)
    reg.upsert_binding(
        machine.ProjectBinding(
            project_id=_PROJECT_ID,
            shared_root=str(shared_root),
            machine_name=_MACHINE,
            enabled=True,
            binding_generation=_REG_GEN,
            runtime_id=ident.runtime_id,
            runtime_root=str(paths.root),
        )
    )
    obs = ObservationIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    actor = _cli_actor()
    for idx in range(16):
        obs.bootstrap_shard_if_missing(f"{idx:02x}", actor=actor, updated_at=_T0)
    return shared_root, runtime_root, store, obs


def _publish_obs_rows(
    store: project.ProjectStore,
    obs: ObservationIndex,
    rows: list[Any],
    *,
    prefix: str,
) -> None:
    from qqtools.plugins.qexp.projections.coverage import MonotonicDelta
    from qqtools.plugins.qexp.projections.observation import observation_shard_hex

    by_shard: dict[str, list[Any]] = {}
    for row in rows:
        by_shard.setdefault(observation_shard_hex(row.task_id), []).append(row)
    actor = _cli_actor()
    for hx, shard_rows in sorted(by_shard.items()):
        scope = kernel.ScopeKey(f"obs:{hx}")
        tx_id = kernel.TxId(f"{prefix}-{hx}")
        store.bump_scope_fences(
            project.BumpScopeFencesRequest(
                touches=(
                    project.ScopeTouch(
                        scope_key=scope,
                        entity_kind="task",
                        subject_id=shard_rows[0].task_id,
                        min_source_rev=max(r.source_task_rev for r in shard_rows),
                        op_kind="upsert",
                    ),
                ),
                tx_id=tx_id,
                updated_at=_T0,
            ),
            actor=actor,
        )
        deltas = tuple(
            MonotonicDelta(tx_id, r.task_id, (r.source_task_rev,), "upsert", 0, r.to_dict()) for r in shard_rows
        )
        assert obs.apply_task_deltas(scope, tx_id, deltas, actor=actor) == "published"


def _make_obs_row(
    tid: kernel.TaskId,
    *,
    group_name: str,
    phase: str = "succeeded",
    rev: int = 1,
) -> Any:
    from qqtools.plugins.qexp.projections.observation import ObservationRow

    ts = _T0.strftime("%Y-%m-%dT%H:%M:%SZ")
    return ObservationRow(
        task_id=tid.value,
        source_task_rev=rev,
        tombstone_bit=0,
        submission_op_id=None,
        name=f"grp-job-{tid.value[-6:]}",
        group_name=group_name,
        phase=phase,
        paused=False,
        phase_changed_at=ts,
        lane="gpu",
        requested_gpus=1,
        requested_cpus=None,
        queue_rank=1 if phase == "queued" else None,
        claim_machine=None,
        current_attempt_id=None,
        created_at=ts,
    )


def test_real_oneshot_worker_group_wait_250_and_600_tasks(tmp_path: Path) -> None:
    """Real OneShotIsolatedPort + entry.worker handles 250 (>126 mapping cap) and 600 (>512 multi-RPC sweep) tasks."""
    shared_root, runtime_root, store, obs = _setup_real_isolated_group_project(tmp_path)

    # 1. 250 tasks in grp-250 (>126 legacy mapping cliff, single typed RPC <=500).
    tids_250 = sorted((_tid(20_000 + i) for i in range(250)), key=lambda t: t.value)
    _publish_obs_rows(
        store, obs, [_make_obs_row(t, group_name="grp-250", phase="succeeded") for t in tids_250], prefix="tx-g250"
    )
    res_250 = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=runtime_root,
        group="grp-250",
        timeout_seconds=15.0,
        use_isolation=True,
        runtime_id=_RUNTIME_ID,
        worker_module=_pkg.module_path("entry.worker"),
        allow_volatile_for_test=True,
    )
    assert res_250.all_terminal is True and res_250.timed_out is False
    assert res_250.succeeded_count == 250 and len(res_250.results) == 250
    assert [it.task_id for it in res_250.results] == [t.value for t in tids_250]

    # 2. 600 tasks in grp-600 (>512 max_entries cap -> 2 real worker RPCs with pinned digest).
    tids_600 = sorted((_tid(30_000 + i) for i in range(600)), key=lambda t: t.value)
    _publish_obs_rows(
        store, obs, [_make_obs_row(t, group_name="grp-600", phase="succeeded") for t in tids_600], prefix="tx-g600"
    )
    real_port = OneShotIsolatedPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        worker_module=_pkg.module_path("entry.worker"),
    )
    rpc_log: list[PortRequest[Any]] = []

    class _SpyPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float) -> PortEvent[Any]:
            rpc_log.append(req)
            return real_port.execute(req, timeout_seconds=timeout_seconds)

    res_600 = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=runtime_root,
        group="grp-600",
        timeout_seconds=20.0,
        isolated_port=_SpyPort(),
        runtime_id=_RUNTIME_ID,
        allow_volatile_for_test=True,
    )
    assert res_600.all_terminal is True and res_600.timed_out is False
    assert res_600.succeeded_count == 600 and len(res_600.results) == 600
    assert [it.task_id for it in res_600.results] == [t.value for t in tids_600]
    assert len(rpc_log) == 2
    assert rpc_log[0].payload.continuation_cursor is None and rpc_log[0].payload.expected_vector_digest is None
    assert rpc_log[1].payload.continuation_cursor is not None and rpc_log[1].payload.expected_vector_digest is not None


def test_real_oneshot_worker_group_wait_600_under_concurrent_unrelated_writes(tmp_path: Path) -> None:
    """600-task multi-page Group wait detects digest change from concurrent unrelated write, restarts, and converges."""
    shared_root, runtime_root, store, obs = _setup_real_isolated_group_project(tmp_path)
    tids_600 = sorted((_tid(40_000 + i) for i in range(600)), key=lambda t: t.value)
    _publish_obs_rows(
        store, obs, [_make_obs_row(t, group_name="grp-conc", phase="succeeded") for t in tids_600], prefix="tx-gconc"
    )
    real_port = OneShotIsolatedPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        worker_module=_pkg.module_path("entry.worker"),
    )
    injected_write = [False]
    rpc_log: list[tuple[PortRequest[Any], PortEvent[Any]]] = []

    class _ConcurrentWriteSpyPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float) -> PortEvent[Any]:
            ev = real_port.execute(req, timeout_seconds=timeout_seconds)
            rpc_log.append((req, ev))
            # Right after Page 1 completes, commit an unrelated task write to mutate the scope vector!
            if not injected_write[0] and req.payload.continuation_cursor is None:
                injected_write[0] = True
                unrelated_tid = _tid(99_999)
                _publish_obs_rows(
                    store,
                    obs,
                    [_make_obs_row(unrelated_tid, group_name="grp-unrelated", phase="queued")],
                    prefix="tx-unrelated",
                )
            return ev

    res = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=runtime_root,
        group="grp-conc",
        timeout_seconds=20.0,
        poll_interval_seconds=0.0,
        isolated_port=_ConcurrentWriteSpyPort(),
        runtime_id=_RUNTIME_ID,
        allow_volatile_for_test=True,
    )
    assert res.all_terminal is True and res.timed_out is False
    assert res.succeeded_count == 600 and len(res.results) == 600
    assert [it.task_id for it in res.results] == [t.value for t in tids_600]
    # RPC 1 (Page 1, old digest) -> RPC 2 (Page 2, STALE VECTOR_CHANGED) -> RPC 3 & 4 (restarted sweep on new digest).
    assert len(rpc_log) == 4
    assert rpc_log[1][1].payload is not None and rpc_log[1][1].payload.verdict is kernel.ProofVerdict.STALE
    assert rpc_log[2][0].payload.continuation_cursor is None and rpc_log[2][0].payload.expected_vector_digest is None
    assert rpc_log[3][0].payload.expected_vector_digest is not None


def test_real_oneshot_worker_fragmented_group_wait_verified_short_pages(tmp_path: Path) -> None:
    """Fragmented 1-entry pages created by incremental deletes make verified short-page progress under (512, 640, 8 MiB)."""
    from qqtools.plugins.qexp.projections.coverage import MonotonicDelta
    from qqtools.plugins.qexp.projections.observation import observation_shard_hex

    shared_root, runtime_root, store, obs = _setup_real_isolated_group_project(tmp_path)
    actor = _cli_actor()

    # Distribute ~540 tasks into each of 12 shards (00..0b) with a 60-char group name (~230 entries/View "1" page)
    # so every shard has 3 View "1" pages with >64 entries each (fast inline manifests, zero two-level overhead).
    frag_group = "grp-frag-" + ("x" * 51)
    target_shards = [f"{i:02x}" for i in range(12)]
    tids_by_shard: dict[str, list[kernel.TaskId]] = {hx: [] for hx in target_shards}
    seed = 500_000
    while any(len(v) < 540 for v in tids_by_shard.values()):
        cand = _tid(seed)
        seed += 1
        hx = observation_shard_hex(cand.value)
        if hx in tids_by_shard and len(tids_by_shard[hx]) < 540:
            tids_by_shard[hx].append(cand)

    all_seed_rows = [
        _make_obs_row(t, group_name=frag_group, phase="succeeded")
        for hx in target_shards
        for t in sorted(tids_by_shard[hx], key=lambda x: x.value)
    ]
    _publish_obs_rows(store, obs, all_seed_rows, prefix="tx-frag-seed")

    # Perform genuine incremental left-to-right deletes on each shard leaving 1 entry per View "1" page!
    kept_tids: list[str] = []
    total_frag_pages = 0
    for hx in target_shards:
        cow = obs.cow_store_for_shard(hx)
        scope = kernel.ScopeKey(f"obs:{hx}")
        snap = store.reader.read_scope_fence(scope, ensure_durable=True)
        assert snap is not None and snap.view_root is not None
        manifest = cow.read_manifest(snap.view_root, expected_digest=snap.view_root_digest)
        v1_refs = [r for r in cow.iter_manifest_page_refs(manifest) if r.min_key[0] == "1"]
        assert len(v1_refs) >= 3
        for p_idx, ref in enumerate(v1_refs):
            page_env = cow.read_page(ref.page_path, expected_digest=ref.content_digest)
            page_tids = [entry["task_id"] for entry in page_env.entries]
            kept_tids.append(page_tids[0])
            to_delete = page_tids[1:]
            if not to_delete:
                continue
            tx_del = kernel.TxId(f"tx-fdel-{hx}-{p_idx:02d}")
            store.bump_scope_fences(
                project.BumpScopeFencesRequest(
                    touches=(
                        project.ScopeTouch(
                            scope_key=scope,
                            entity_kind="task",
                            subject_id=to_delete[0],
                            min_source_rev=2,
                            op_kind="delete",
                        ),
                    ),
                    tx_id=tx_del,
                    updated_at=_T0,
                ),
                actor=actor,
            )
            del_deltas = tuple(MonotonicDelta(tx_del, tid_s, (2,), "delete", 1, None) for tid_s in to_delete)
            assert obs.apply_task_deltas(scope, tx_del, del_deltas, actor=actor) == "published"
        snap_after = store.reader.read_scope_fence(scope, ensure_durable=True)
        assert snap_after is not None and snap_after.view_root is not None
        manifest_after = cow.read_manifest(snap_after.view_root, expected_digest=snap_after.view_root_digest)
        frag_v1_refs = [r for r in cow.iter_manifest_page_refs(manifest_after) if r.min_key[0] == "1"]
        assert len(frag_v1_refs) >= 2
        total_frag_pages += len(frag_v1_refs)
    assert total_frag_pages >= 24

    # Grow obs:00..05 to 176 CAS versions (12 ops/shard) and obs:06..0f to 192 CAS versions (13 ops/shard):
    # P1 = 6*12 + 10*13 = 202 ops, phase2_hold = 404 ops, 16 manifests = 16 ops -> 622 ops, leaving 18 data-page ops
    # inside the unmodified production (512, 640, 8 MiB) budget so RPC 1 MUST return a verified short page!
    for idx in range(16):
        sk = kernel.ScopeKey(f"obs:{idx:02x}")
        sdir = store.layout.scope_dir(sk)
        snap = store.reader.read_scope_fence(sk, ensure_durable=True)
        assert snap is not None
        staging = storage.StagingArea(store.layout.tmp_dir, "test", f"grow-frag-{idx:02x}")
        cell = storage.VersionedCasCell(
            sdir, staging, max_bytes=project.SCOPE_FENCE_MAX_BYTES, lock_key=store.locks.scope_key(sk)
        )
        cur_rev = snap.rev.value
        cur_inc = snap.cell_incarnation.value
        payload = snap.to_payload()
        existing = [p for p in sdir.iterdir() if p.name.startswith("v") and p.name.endswith(".json")]
        target_v = 176 if idx < 6 else 192
        need = target_v - len(existing)
        with (
            store.locks.shared(store.locks.schema_key(), create=False),
            store.locks.exclusive(store.locks.scope_key(sk)),
        ):
            for _ in range(max(0, need)):
                nxt = cur_rev + 1
                payload["covered_rev"] = nxt
                won = cell.cas_publish(
                    cur_rev,
                    payload,
                    tx_id=f"tx-grow-{idx:02x}-{nxt}",
                    commit_nonce=f"nonce-{idx:02x}-{nxt}",
                    causal_chain_verifier=lambda *_: True,
                    expected_incarnation=cur_inc,
                )
                assert isinstance(won, storage.Won)
                cur_rev = nxt

    real_port = OneShotIsolatedPort(
        runtime_root,
        runtime_id=_RUNTIME_ID,
        worker_module=_pkg.module_path("entry.worker"),
    )
    pages_seen: list[ObserveScopeStateResponsePayload] = []

    class _ShortPageSpyPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float) -> PortEvent[Any]:
            ev = real_port.execute(req, timeout_seconds=timeout_seconds)
            if isinstance(ev.payload, ObserveScopeStateResponsePayload):
                pages_seen.append(ev.payload)
            return ev

    res = wait_for_tasks(
        (),
        shared_root=shared_root,
        runtime_root=runtime_root,
        group=frag_group,
        timeout_seconds=20.0,
        isolated_port=_ShortPageSpyPort(),
        runtime_id=_RUNTIME_ID,
        allow_volatile_for_test=True,
    )
    assert res.all_terminal is True and res.timed_out is False
    assert [it.task_id for it in res.results] == sorted(kept_tids)
    # Prove genuine verified short-page forward progress across >= 2 real worker RPCs (< 500 tasks total!).
    assert len(pages_seen) >= 2
    assert pages_seen[0].verdict is kernel.ProofVerdict.VERIFIED
    assert pages_seen[0].more is True and 1 <= len(pages_seen[0].task_states) < len(kept_tids)
    assert all(p.scope_vector_digest == pages_seen[0].scope_vector_digest for p in pages_seen)


def test_b_p1_4_timed_wait_mode_any_short_circuits_after_group_sweep_and_first_point_hit(tmp_path: Path) -> None:
    """B-P1-4: Timed mode='any' returns immediately once satisfied by Group sweep or 1st verified point RPC."""
    from qqtools.plugins.qexp.isolation import ObservedTaskState

    shared_root, runtime_root, _store, _obs = _setup_real_isolated_group_project(tmp_path)
    tids_sorted = sorted((_tid(71_001), _tid(71_002), _tid(71_003)), key=lambda t: t.value)
    t_ext_early, t_grp_member, t_ext_late = tids_sorted
    vec_digest = kernel.Digest("a" * 64)

    # Case 1: Complete Group sweep has 1 succeeded member + 2 explicit outside tasks (one sorting before, one after)
    # whose point RPCs would time out. mode="any" MUST return timed_out=False with 0 point RPCs!
    point_rpcs_case1: list[kernel.TaskId] = []

    class _GroupDonePointTimeoutPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float) -> PortEvent[Any]:
            payload = req.payload
            if payload.task_id is None:
                return PortEvent(
                    request_id=req.request_id,
                    tx_id=req.tx_id,
                    operation_kind=req.operation_kind,
                    binding_key=req.binding_key,
                    executor_epoch=kernel.Epoch(1),
                    registry_revision=req.registry_revision,
                    authority_status=kernel.AuthorityStatus.CURRENT,
                    effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                    reason=None,
                    payload=ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=kernel.ProofVerdict.VERIFIED,
                        scope_vector_digest=vec_digest,
                        task_states=(ObservedTaskState(t_grp_member, "succeeded"),),
                        more=False,
                    ),
                    worker_slot=None,
                    latency_ms=1.0,
                )
            point_rpcs_case1.append(payload.task_id)
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=kernel.Epoch(1),
                registry_revision=req.registry_revision,
                authority_status=kernel.AuthorityStatus.CURRENT,
                effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                reason=IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(),
                payload=None,
                worker_slot=None,
                latency_ms=10.0,
            )

    res1 = wait_for_tasks(
        (t_ext_early, t_ext_late),
        shared_root=shared_root,
        runtime_root=runtime_root,
        group="any-grp",
        mode="any",
        timeout_seconds=5.0,
        isolated_port=_GroupDonePointTimeoutPort(),
        runtime_id=_RUNTIME_ID,
        allow_volatile_for_test=True,
    )
    assert res1.timed_out is False
    assert res1.succeeded_count == 1
    assert point_rpcs_case1 == []
    assert [r.task_id for r in res1.results] == [t_ext_early.value, t_grp_member.value, t_ext_late.value]

    # Case 2: Group sweep has only a running member; 1st explicit outside task (t_ext_early) succeeds on point RPC,
    # 2nd explicit outside task (t_ext_late) would time out. Must stop immediately after 1st point RPC!
    point_rpcs_case2: list[kernel.TaskId] = []

    class _FirstPointWinsPort:
        def execute(self, req: PortRequest[Any], *, timeout_seconds: float) -> PortEvent[Any]:
            payload = req.payload
            if payload.task_id is None:
                return PortEvent(
                    request_id=req.request_id,
                    tx_id=req.tx_id,
                    operation_kind=req.operation_kind,
                    binding_key=req.binding_key,
                    executor_epoch=kernel.Epoch(1),
                    registry_revision=req.registry_revision,
                    authority_status=kernel.AuthorityStatus.CURRENT,
                    effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                    reason=None,
                    payload=ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=kernel.ProofVerdict.VERIFIED,
                        scope_vector_digest=vec_digest,
                        task_states=(ObservedTaskState(t_grp_member, "running"),),
                        more=False,
                    ),
                    worker_slot=None,
                    latency_ms=1.0,
                )
            point_rpcs_case2.append(payload.task_id)
            if payload.task_id == t_ext_early:
                return PortEvent(
                    request_id=req.request_id,
                    tx_id=req.tx_id,
                    operation_kind=req.operation_kind,
                    binding_key=req.binding_key,
                    executor_epoch=kernel.Epoch(1),
                    registry_revision=req.registry_revision,
                    authority_status=kernel.AuthorityStatus.CURRENT,
                    effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                    reason=None,
                    payload=ObserveScopeStateResponsePayload(
                        scope_kind="attempt",
                        verdict=kernel.ProofVerdict.VERIFIED,
                        summary_entries={
                            "task_id": t_ext_early.value,
                            "task_phase": "succeeded",
                            "shared_settled": "true",
                        },
                    ),
                    worker_slot=None,
                    latency_ms=1.0,
                )
            return PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=kernel.Epoch(1),
                registry_revision=req.registry_revision,
                authority_status=kernel.AuthorityStatus.CURRENT,
                effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                reason=IsolationReasonCode.ONESHOT_TIMEOUT.to_ref(),
                payload=None,
                worker_slot=None,
                latency_ms=10.0,
            )

    res2 = wait_for_tasks(
        (t_ext_early, t_ext_late),
        shared_root=shared_root,
        runtime_root=runtime_root,
        group="any-grp",
        mode="any",
        timeout_seconds=5.0,
        isolated_port=_FirstPointWinsPort(),
        runtime_id=_RUNTIME_ID,
        allow_volatile_for_test=True,
    )
    assert res2.timed_out is False
    assert res2.succeeded_count == 1
    assert point_rpcs_case2 == [t_ext_early]
    assert [r.task_id for r in res2.results] == [t_ext_early.value, t_grp_member.value, t_ext_late.value]
