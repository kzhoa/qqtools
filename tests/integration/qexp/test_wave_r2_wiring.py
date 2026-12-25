"""Regression tests for Wave R2 live daemon subsystem wiring (P0-5, P0-8..P0-13)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, machine, project, storage
from qqtools.plugins.qexp.agent.dispatch import DispatchCoordinator, RegistrationRenewalHealth
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitLane
from qqtools.plugins.qexp.agent.local_probes import GpuProbeRequest, GpuProbeSnapshot
from qqtools.plugins.qexp.agent.progress_mailbox import LiveAttemptRef, ProgressMailboxReader
from qqtools.plugins.qexp.agent.reactor import AgentReactor
from qqtools.plugins.qexp.agent.state import QuiescenceLane, ReactorState
from qqtools.plugins.qexp.app.commands import setup_lifecycle, submission, task_ops
from qqtools.plugins.qexp.app.notifications.delivery import _task_event
from qqtools.plugins.qexp.app.queries import QueryFacade, list_machines
from qqtools.plugins.qexp.execution.evidence import progress_mailbox_path
from qqtools.plugins.qexp.isolation import (
    BindingKey,
    ObserveCandidatesResponsePayload,
    OperationKind,
    PortEvent,
    PortRequest,
)
from qqtools.plugins.qexp.machine.external_vram import ExternalVramSnapshot
from qqtools.plugins.qexp.project.execution_claim import AuthorizeLaunchRequest, CommitClaimRequest
from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest
from qqtools.plugins.qexp.project.registration import MachineSnapshotRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest

pytestmark = [pytest.mark.integration]


@pytest.fixture
def work_root() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="qexp-wave-r2-", dir="/tmp") as raw:
        yield Path(raw)


def test_progress_mailbox_reader_resolves_machine_paths(work_root: Path) -> None:
    """P0-5: ProgressMailboxReader resolves progress.json directly from MachinePaths."""
    rt = work_root / "rt"
    paths = machine.MachinePaths(rt, allow_volatile_for_test=True)
    pid = kernel.ProjectId("proj-mb-1")
    tid = kernel.TaskId("000000000001")
    aid = kernel.AttemptId(tid, 1)
    ftok = kernel.FencingToken(1)
    mb_path = progress_mailbox_path(rt, pid, aid)
    mb_path.parent.mkdir(parents=True, exist_ok=True)
    mb_path.write_text(
        json.dumps(
            {
                "protocol_version": 3,
                "update_id": "u-7",
                "local_seq": 7,
                "activity": {"stage": "train", "current": 5, "total": 10, "unit": "epoch", "message": None},
                "overall": {"current": 5, "total": 10, "unit": "epoch", "label": None},
                "metrics": {},
                "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
            }
        ),
        encoding="utf-8",
    )

    reader = ProgressMailboxReader(paths, startup_sequence=1)
    samples = reader.poll_batch((LiveAttemptRef(pid, tid, aid, ftok),))
    assert len(samples) == 1
    assert samples[0].progress_seq == 1_000_000_007
    assert samples[0].payload["local_seq"] == 7


def test_dispatch_vram_prefer_clean_vs_avoid(work_root: Path) -> None:
    """P0-11: prefer-clean keeps busy GPUs as fallback ordered after clean GPUs; avoid excludes busy GPUs."""
    rt = work_root / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    paths = machine.MachinePaths(rt, allow_volatile_for_test=True)
    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    ledger = machine.CapacityLedger(paths)
    ledger.run_cold_start_census(blocking=True)
    lane = LocalCommitLane(ledger)
    try:
        st = ReactorState(
            runtime_id=ident.runtime_id,
            instance_id=kernel.InstanceId("1" * 32),
            startup_sequence=1,
            host_id=ident.host_id,
            boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
            pid=100,
            start_ticks=100,
            executor_epoch=kernel.Epoch(1),
        )

        class _DummyPort:
            def submit(self, req: Any) -> None:
                pass

            def poll(self, *, now_mono: float, max_events: int = 32) -> tuple[Any, ...]:
                return ()

            def poll_interests(self) -> tuple[Any, ...]:
                return ()

            def in_flight_bindings(self) -> frozenset[Any]:
                return frozenset()

            def has_unfinished_work(self) -> bool:
                return False

        dispatch = DispatchCoordinator(
            st,
            _DummyPort(),  # type: ignore[arg-type]
            lane,
            ledger=ledger,
            machine_name=kernel.MachineName("box1"),
            runtime_root=rt,
        )
        ext = ExternalVramSnapshot(
            observed_at="2026-12-23T12:00:00Z",
            status="ok",
            accounting_mode="process_level",
            per_gpu_external_mib={0: 8192, 1: 0},
        )
        st.gpu_probe = GpuProbeSnapshot(
            status="available",
            observed_mono=time.monotonic(),
            observed_at="2026-12-23T12:00:00Z",
            visible_gpu_ids=(0, 1),
            draining_gpu_ids=(),
            external_busy_gpu_ids=(0,),
            idle_excluded_gpu_ids=(),
            external_vram_policy="prefer-clean",
            policy_revision=kernel.Revision(1),
            external_vram=ext,
        )
        usable_pc, free_pc, _, _, _ = dispatch._local_capacity_snapshot()
        assert usable_pc == (0, 1)
        assert free_pc == (1, 0)  # Clean GPU 1 ranked first, busy GPU 0 kept as fallback!

        st.gpu_probe = GpuProbeSnapshot(
            status="available",
            observed_mono=time.monotonic(),
            observed_at="2026-12-23T12:00:00Z",
            visible_gpu_ids=(0, 1),
            draining_gpu_ids=(),
            external_busy_gpu_ids=(0,),
            idle_excluded_gpu_ids=(),
            external_vram_policy="skip-busy",
            policy_revision=kernel.Revision(1),
            external_vram=ext,
        )
        usable_av, free_av, _, _, _ = dispatch._local_capacity_snapshot()
        assert usable_av == (1,)
        assert free_av == (1,)
    finally:
        lane.stop()


def test_reactor_probes_borrow_after_primary_exhaustion(work_root: Path) -> None:
    """P0-8: Reactor enqueues ObserveCandidates(admission_role='borrow') when primary lane exhausts."""
    rt = work_root / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    paths = machine.MachinePaths(rt, allow_volatile_for_test=True)
    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    ledger = machine.CapacityLedger(paths)
    ledger.run_cold_start_census(blocking=True)
    lane = LocalCommitLane(ledger)

    from qqtools.plugins.qexp.isolation import PoolHealthSnapshot, SubmitReceipt

    class _FakePort:
        def __init__(self) -> None:
            self.submitted: list[PortRequest[Any]] = []
            self.events: list[PortEvent[Any]] = []

        @property
        def current_epoch(self) -> kernel.Epoch:
            return kernel.Epoch(1)

        def submit(self, req: PortRequest[Any], *_args: Any, **_kwargs: Any) -> SubmitReceipt:
            self.submitted.append(req)
            return SubmitReceipt(
                req.request_id, req.tx_id, req.operation_kind, req.binding_key, kernel.Epoch(1), 0, 0.0
            )

        def poll(self, *, now_mono: float, max_events: int = 32) -> tuple[PortEvent[Any], ...]:
            out = tuple(self.events[:max_events])
            del self.events[:max_events]
            return out

        def poll_interests(self) -> tuple[Any, ...]:
            return ()

        def in_flight_bindings(self) -> frozenset[Any]:
            return frozenset()

        def has_unfinished_work(self) -> bool:
            return False

        def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
            return PoolHealthSnapshot(
                protocol_version=2,
                executor_epoch=kernel.Epoch(1),
                epoch_active=True,
                epoch_mode="normal",
                capacity=4,
                supported_hang_limit=2,
                active_worker_count=0,
                idle_worker_count=4,
                overdue_worker_count=0,
                foreign_occupied_slot_count=0,
                unreaped_worker_count=0,
                buffered_event_count=len(self.events),
                free_slot_count=4,
                envelope="healthy",
                oldest_overdue_mono=None,
                blocking_project_ids=(),
                slot_states=(),
            )

    try:
        pid = kernel.ProjectId("proj-borrow-1")
        bgen = kernel.Incarnation("gen-borrow-1")
        bk = BindingKey(ident.runtime_id, pid, bgen)
        binding = machine.ProjectBinding(
            project_id=pid,
            shared_root=str(work_root / "shared"),
            machine_name=kernel.MachineName("box1"),
            enabled=True,
            binding_generation=bgen,
            runtime_id=ident.runtime_id,
            runtime_root=str(rt),
        )
        st = ReactorState(
            runtime_id=ident.runtime_id,
            instance_id=kernel.InstanceId("2" * 32),
            startup_sequence=1,
            host_id=ident.host_id,
            boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
            pid=100,
            start_ticks=100,
            executor_epoch=kernel.Epoch(1),
            agent_mode="daemon",
            loop_interval_s=5.0,
            cold_census_complete=True,
        )
        port = _FakePort()
        from qqtools.plugins.qexp.execution.launcher import DetachedRunnerLauncher

        launcher = DetachedRunnerLauncher()
        dispatch = DispatchCoordinator(
            st,
            port,  # type: ignore[arg-type]
            lane,
            ledger=ledger,
            launcher=launcher,
            machine_name=kernel.MachineName("box1"),
            runtime_root=rt,
            available_gpus=(0,),
            runner_argv_builder=lambda **_kw: ("/usr/bin/python3",),
        )
        reactor = AgentReactor(st, port, lane, dispatch, launcher=launcher)  # type: ignore[arg-type]
        try:
            reactor._working_set.sync_registry_bindings((binding,), registry_revision=kernel.Revision(1), now_mono=10.0)
            dispatch._sync_roster()
            dispatch._snaps[bk].due = 999.0
            st.bindings[bk].snapshot_instance_id = st.instance_id
            st.bindings[bk].outbox_tail_confirmed = True
            dispatch._rhealth[bk] = RegistrationRenewalHealth(bk, status="renewed", last_renewed_mono=10.0)
            dig = kernel.Digest("a" * 64)
            reactor._working_set.mark_lane_state(
                pid, QuiescenceLane.SCHEDULER, "active", scope_vector_digest=dig, now_mono=10.0
            )
            reactor._last_res_obs_mono[bk] = 10.0

            # Tick 1: primary GPU scan.
            o1 = reactor.run_once(now_mono=10.1, now_wall=1_766_365_210.0)
            cands = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
            assert len(cands) == 1, (o1.errors, [r.operation_kind for r in port.submitted], st.bindings[bk])
            assert cands[0].payload.lane == "gpu"
            assert cands[0].payload.admission_role == "primary"

            # Deliver VERIFIED empty primary GPU response.
            port.events.append(
                PortEvent(
                    request_id=cands[0].request_id,
                    tx_id=cands[0].tx_id,
                    binding_key=bk,
                    operation_kind=OperationKind.OBSERVE_CANDIDATES,
                    executor_epoch=kernel.Epoch(1),
                    registry_revision=kernel.Revision(1),
                    authority_status=kernel.AuthorityStatus.CURRENT,
                    effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                    reason=None,
                    worker_slot=0,
                    latency_ms=1.0,
                    payload=ObserveCandidatesResponsePayload(
                        round_id=cands[0].payload.round_id,
                        verdict=kernel.ProofVerdict.VERIFIED,
                        candidate_task_ids=(),
                        scope_vector_digest=dig,
                    ),
                )
            )
            # Tick 2: CPU primary scan (since free_cpus >= 1).
            reactor.run_once(now_mono=10.2, now_wall=1_766_365_210.0)
            cands = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
            assert len(cands) == 2 and cands[1].payload.lane == "cpu" and cands[1].payload.admission_role == "primary"

            # Deliver VERIFIED empty primary CPU response.
            port.events.append(
                PortEvent(
                    request_id=cands[1].request_id,
                    tx_id=cands[1].tx_id,
                    binding_key=bk,
                    operation_kind=OperationKind.OBSERVE_CANDIDATES,
                    executor_epoch=kernel.Epoch(1),
                    registry_revision=kernel.Revision(1),
                    authority_status=kernel.AuthorityStatus.CURRENT,
                    effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                    reason=None,
                    worker_slot=0,
                    latency_ms=1.0,
                    payload=ObserveCandidatesResponsePayload(
                        round_id=cands[1].payload.round_id,
                        verdict=kernel.ProofVerdict.VERIFIED,
                        candidate_task_ids=(),
                        scope_vector_digest=dig,
                    ),
                )
            )
            # Tick 3: both primary lanes exhausted -> reactor MUST probe borrow!
            reactor.run_once(now_mono=10.3, now_wall=1_766_365_210.0)
            cands = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_CANDIDATES]
            assert len(cands) == 3
            assert cands[2].payload.admission_role == "borrow"
        finally:
            reactor.close()
    finally:
        lane.stop()


def test_terminal_notification_reads_last_archive_and_machine_list_reads_snapshot(work_root: Path) -> None:
    """P0-9 & P0-13: _task_event populates exit_code/machine/timestamps from last_archive_ref; list_machines reads snapshot."""
    rt = work_root / "rt"
    proj_dir = work_root / "proj"
    proj_dir.mkdir()
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    shared_root = setup_lifecycle.init_project(proj_dir, machine_name="box1").shared_root
    binding = setup_lifecycle.register_project(rt, shared_root, allow_volatile_for_test=True)

    store = task_ops.build_project_store(shared_root, actor=task_ops.default_cli_actor("box1"), runtime_root=rt)
    w_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.WORKER,
        delegator=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=kernel.MachineName("box1"),
        runtime_id=binding.runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=binding.binding_generation,
    )
    # Publish worker-shaped machine snapshot (usable_gpu_count / free_cpu_count / observed_at).
    store.publish_machine_snapshot(
        MachineSnapshotRequest(
            machine_name=kernel.MachineName("box1"),
            runtime_id=binding.runtime_id,
            registration_generation=binding.binding_generation,
            section="summary",
            payload={
                "usable_gpu_count": 4,
                "free_gpu_count": 3,
                "usable_cpu_count": 16,
                "free_cpu_count": 12,
                "observed_at": "2026-12-23T12:00:00Z",
                "drain_active": False,
            },
            updated_at="2026-12-23T12:00:00Z",
        ),
        actor=w_actor,
    )
    facade = QueryFacade(shared_root=shared_root, runtime_root=rt)
    mlist = list_machines(facade, shared_root=shared_root)
    assert len(mlist.machines) == 1
    assert mlist.machines[0]["usable_gpus"] == 4
    assert mlist.machines[0]["free_cpus"] == 12

    # Submit, claim, authorize, and commit_terminal -> verify _task_event extracts archive metadata!
    sub = submission.submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=(sys.executable, "-c", "pass"),
                    working_directory=str(proj_dir),
                    lane=kernel.Lane.CPU,
                    requested_gpus=0,
                    requested_cpus=1,
                    name="notif-archive-test",
                    placement=kernel.TaskPlacement(
                        mode=kernel.PlacementMode.MACHINES,
                        machines=(kernel.MachineName("box1"),),
                    ),
                ),
            ),
            idempotency_key="wave-r2-notif-1",
        ),
        shared_root=shared_root,
        actor=task_ops.default_cli_actor("box1"),
        runtime_root=rt,
        activate=False,
        allow_volatile_for_test=True,
    )
    tid = kernel.TaskId(sub.task_ids[0])
    acq = kernel.AcquisitionId("acq-r2-notif")
    c_out = store.commit_claim(
        CommitClaimRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-r2-claim"),
            machine_name=kernel.MachineName("box1"),
            acquisition_id=acq,
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        ),
        actor=w_actor,
    )
    assert c_out.active_claim is not None
    aid, ftok = c_out.active_claim.attempt_id, c_out.active_claim.fencing_token
    store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=kernel.TxId("tx-r2-auth"),
            attempt_id=aid,
            fencing_token=ftok,
            machine_name=kernel.MachineName("box1"),
            acquisition_id=acq,
            launch_id=kernel.LaunchId("lnch-r2-00000001"),
        ),
        actor=w_actor,
    )
    t_out = store.commit_terminal(
        CommitTerminalRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=ftok,
            terminal_phase="failed",
            tx_id=kernel.TxId("tx-r2-term"),
            exit_code=42,
            completed_at=kernel.format_utc_seconds(datetime.now(timezone.utc)),
        ),
        actor=w_actor,
    )
    assert t_out.task is not None
    assert t_out.task.current_attempt is None and t_out.task.active_claim is None
    ev = project.TaskUpsertedEvent(
        task_id=tid,
        task_rev=t_out.task.rev or kernel.Revision(1),
        tx_id=kernel.TxId("tx-r2-term"),
        previous_ready_owner=None,
        current_ready_owner=None,
        entered_terminal=True,
        snapshot=t_out.task,
    )
    payload = _task_event(ev, store.layout, binding.project_id.value, "box1")
    assert payload is not None
    assert payload.attempt_id == aid.value
    assert payload.exit_code == 42
    assert payload.execution_machine_name == "box1"
    assert payload.execution_started_at is not None
    assert payload.duration_ms is not None and payload.duration_ms >= 0
