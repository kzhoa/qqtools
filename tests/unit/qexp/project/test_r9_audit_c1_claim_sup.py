"""Focused regression tests for Round-9 Track-1 C1 fixes (T1-P0-1, T1-P1-1).

- T1-P0-1: ``commit_claim`` must only touch ``ready:gather.<machine>`` when ``clear_slot`` is True,
  not when clearing a stale task gather overlay (``clear_overlay=True, clear_slot=False``).
- T1-P1-1: ``AttemptSupervisor`` catches ``(ExecutionError, StorageError, OSError)`` at all
  remaining termination/launch-gate call sites so one failing attempt cannot starve siblings.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.execution import errors as exec_errors
from qqtools.plugins.qexp.execution import launch_gate, reconciliation, termination
from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor
from qqtools.plugins.qexp.machine import LocalResponsibilityState
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest
from qqtools.plugins.qexp.project.gather import ArmGatherRequest, GatherSlotSnapshot
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl
from qqtools.plugins.qexp.storage.errors import StorageError

_BOOT = kernel.BootId("11111111-1111-4111-8111-111111111111")
_M1 = kernel.MachineName("gpu-01")
_PROJECT_ID = kernel.ProjectId("proj-001")
_T0 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)
_T0_STR = kernel.format_utc_seconds(_T0)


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


def _init_project_store(tmp_path: Path) -> project.ProjectStore:
    root = tmp_path / "proj" / ".qexp"
    durable = storage.DurableStore()
    project.initialize_shared_root(root, storage=durable, created_at=_T0)
    base = project.ProjectStore(
        root,
        storage=durable,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _T0,
    )
    sink = ProjectionSinkImpl(base, default_actor=_cli_actor(), storage=durable, locks=base.locks)
    store = project.ProjectStore(
        root,
        storage=durable,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _T0,
    )
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_M1,
            runtime_id=kernel.RuntimeId("1" * 64),
            shared_root=root,
            host_id=kernel.HostId("host-1"),
            registration_generation=kernel.Incarnation("gen-0001"),
            now_utc=_T0,
        ),
        actor=_agent_actor(),
    )
    return store


def _submit_gpu_task(store: project.ProjectStore, task_id: str, *, op_id: str, gpus: int = 1) -> kernel.TaskId:
    tid = kernel.TaskId(task_id)
    prep = store.prepare_submission(
        SubmissionRequest(
            operation_id=kernel.OperationId(op_id),
            idempotency_key=f"idem-{op_id}",
            items=(
                SubmissionItemInput(
                    task_id=tid,
                    name=f"t-{task_id}",
                    command=("echo", "ok"),
                    working_directory="/tmp",
                    lane=kernel.Lane.GPU,
                    requested_gpus=gpus,
                    placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)),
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
# T1-P0-1: commit_claim gather scope touch
# ---------------------------------------------------------------------------


def test_commit_claim_stale_overlay_idle_slot_does_not_poison_gather_scope(tmp_path: Path) -> None:
    store = _init_project_store(tmp_path)
    task_id = _submit_gpu_task(store, "000000000001", op_id="op-stale-1", gpus=1)
    gather_scope = kernel.ScopeKey(f"ready:gather.{_M1.value}")
    view = kernel.MachineView(machine_name=_M1, visible_gpus=(0, 1, 2, 3), reserved_gpus=(0,))

    # Arm gather normally, then force the machine gather slot back to IDLE to simulate a stale task overlay.
    arm = store.arm_gather(
        ArmGatherRequest(task_id=task_id, machine_name=_M1, machine_view=view, authority_known=True),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert arm.status == "armed"
    slot_before = store.reader.read_gather_slot(_M1, ensure_durable=True)
    assert slot_before.phase == "ACTIVE"
    with store.locks.hierarchy.acquire(store.locks.gather_key(_M1), mode="exclusive"):
        cleared = store._services().execution_claim_service._cas_gather_slot_idle(
            slot_before,
            tx_id=kernel.TxId("tx-gth-force-idle"),
            actor=_cli_actor(),
            updated_at=_T0_STR,
        )
    assert cleared is not None and cleared.phase == "IDLE"

    fence_before = store.reader.read_scope_fence(gather_scope, ensure_durable=True)
    task_before = store.reader.read_task(task_id, ensure_durable=True)
    assert task_before is not None and task_before.scheduling.gather is not None

    outcome = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-clm-stale-1"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-stale-0001"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock("obs-stale-1"),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=_agent_actor(),
    )
    assert outcome.status == "committed"
    assert outcome.task is not None and outcome.task.scheduling.gather is None
    assert outcome.gather_slot is None
    assert not any(ev.__class__.__name__ == "GatherSlotUpdatedEvent" for ev in outcome.events)

    # ready:gather.<machine> must be completely untouched (zero pending intents, same rev & gather_rev).
    fence = store.reader.read_scope_fence(gather_scope, ensure_durable=True)
    assert fence_before is not None and fence is not None
    assert dict(fence.pending) == {}
    assert fence.rev == fence_before.rev
    assert dict(fence.domain_meta) == dict(fence_before.domain_meta)


def test_commit_claim_active_slot_still_clears_slot_and_resolves_gather_scope(tmp_path: Path) -> None:
    store = _init_project_store(tmp_path)
    task_id = _submit_gpu_task(store, "000000000002", op_id="op-active-1", gpus=1)
    gather_scope = kernel.ScopeKey(f"ready:gather.{_M1.value}")
    view = kernel.MachineView(machine_name=_M1, visible_gpus=(0, 1, 2, 3), reserved_gpus=(0,))

    arm = store.arm_gather(
        ArmGatherRequest(task_id=task_id, machine_name=_M1, machine_view=view, authority_known=True),
        actor=_cli_actor(),
        updated_at=_T0,
    )
    assert arm.status == "armed"
    slot_before = store.reader.read_gather_slot(_M1, ensure_durable=True)
    assert slot_before.phase == "ACTIVE" and slot_before.rev is not None

    outcome = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-clm-active-1"),
            machine_name=_M1,
            acquisition_id=kernel.AcquisitionId("acq-active-0001"),
            assigned_gpus=(0,),
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock("obs-active-1"),
            lease_ttl_seconds=120.0,
            updated_at=_T0,
        ),
        actor=_agent_actor(),
    )
    assert outcome.status == "committed"
    assert outcome.task is not None and outcome.task.scheduling.gather is None
    assert isinstance(outcome.gather_slot, GatherSlotSnapshot)
    assert outcome.gather_slot.phase == "IDLE"
    assert outcome.gather_slot.rev is not None and outcome.gather_slot.rev.value == slot_before.rev.value + 1
    assert any(ev.__class__.__name__ == "GatherSlotUpdatedEvent" for ev in outcome.events)

    fence = store.reader.read_scope_fence(gather_scope, ensure_durable=True)
    assert fence is None or dict(fence.pending) == {}


# ---------------------------------------------------------------------------
# T1-P1-1: supervisor fault isolation across all 3 call sites
# ---------------------------------------------------------------------------


def _make_supervisor(tmp_path: Path) -> tuple[AttemptSupervisor, MagicMock]:
    diag = MagicMock()
    caps = (
        kernel.PrincipalCapabilities.OBSERVE
        | kernel.PrincipalCapabilities.MUTATE_CAPACITY
        | kernel.PrincipalCapabilities.SEND_SIGNAL
    )
    sup = AttemptSupervisor(
        machine_root=tmp_path / "machine",
        instance_id=kernel.InstanceId("b" * 32),
        capabilities=caps,
        responsibilities=MagicMock(poll_completed_transitions=lambda: (), read_responsibility=lambda _a: None),
        sync_sink=MagicMock(poll_results=lambda: ()),
        diagnostics=diag,
        locks=storage.LockHierarchy(),
        storage=storage.DurableStore(),
        now_utc_fn=lambda: _T0_STR,
        monotonic_fn=lambda: 100.0,
    )
    return sup, diag


def _make_rec(acq_str: str, task_str: str, state: LocalResponsibilityState) -> MagicMock:
    tid = kernel.TaskId(task_str)
    rec = MagicMock()
    rec.acquisition_id = kernel.AcquisitionId(acq_str)
    rec.state = state
    rec.tier = "HOT"
    rec.identity.project_id = _PROJECT_ID
    rec.identity.binding_gen = kernel.Incarnation("bg-1")
    rec.identity.task_id = tid
    rec.identity.attempt_id = kernel.AttemptId(tid, 1)
    rec.identity.fencing_token = kernel.FencingToken(1)
    rec.send_gate.tx_id = None
    rec.execution.process_identity = None
    rec.execution.launch_claimant = None
    return rec


def _seal_action(acq: str, task: str) -> reconciliation.SealCompensatedClosed:
    tid = kernel.TaskId(task)
    return reconciliation.SealCompensatedClosed(
        project_id=_PROJECT_ID,
        task_id=tid,
        attempt_id=kernel.AttemptId(tid, 1),
        acquisition_id=kernel.AcquisitionId(acq),
        fencing_token=kernel.FencingToken(1),
        launch_id=kernel.LaunchId(f"lnch-{acq}"),
        runner_nonce=kernel.Nonce("b" * 32),
        cause="test_abort",
    )


def _make_budget(items: int = 16, ops: int = 32) -> kernel.WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=1024 * 1024,
            soft_deadline_ms=10_000,
            initial_batch_size=4,
        ),
        clock_ns=_clock,
    )


def _fault_codes(diag: MagicMock) -> list[str]:
    return [c.args[0] for c in diag.record_fault.call_args_list]


@pytest.mark.parametrize(
    "exc",
    [
        exec_errors.EvidenceCorruptError("corrupt_launch_aborted", "bad file"),
        StorageError("storage_io_error", "disk hiccup"),
    ],
)
def test_supervisor_seal_compensated_closed_isolates_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    sup, diag = _make_supervisor(tmp_path)
    rec = _make_rec("acq-1", "000000000011", LocalResponsibilityState.RESERVED_UNSENT)
    called: list[str] = []

    def fake_seal(*, machine_root: Path, record: Any, blocking: bool) -> None:
        called.append(record.attempt_id.value)
        if record.attempt_id.value == "000000000011-attempt-1":
            raise exc

    monkeypatch.setattr(launch_gate, "seal_launch_aborted", fake_seal)

    transitions, sync_sent, cleanups, deferred = sup._execute_actions(
        rec,
        (_seal_action("acq-1", "000000000011"), _seal_action("acq-2", "000000000012")),
        emit_shared=False,
        allow_local=True,
    )
    assert (transitions, sync_sent, cleanups, deferred) == (0, 0, 0, 0)
    assert called == ["000000000011-attempt-1", "000000000012-attempt-1"]
    assert "launch_gate_seal_failed" in _fault_codes(diag)


def test_supervisor_seal_compensated_closed_preserves_busy_deferral(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sup, diag = _make_supervisor(tmp_path)
    rec = _make_rec("acq-1", "000000000011", LocalResponsibilityState.RESERVED_UNSENT)

    def fake_seal(*, machine_root: Path, record: Any, blocking: bool) -> None:
        raise exec_errors.LaunchGateError("launch_gate_busy", "locked")

    monkeypatch.setattr(launch_gate, "seal_launch_aborted", fake_seal)
    _, _, _, deferred = sup._execute_actions(
        rec,
        (_seal_action("acq-1", "000000000011"),),
        emit_shared=False,
        allow_local=True,
    )
    assert deferred == 1
    assert _fault_codes(diag) == []


@pytest.mark.parametrize(
    "exc",
    [
        exec_errors.EvidenceCorruptError("corrupt_term", "bad decision"),
        StorageError("storage_io_error", "read error"),
    ],
)
def test_supervisor_step_safety_record_isolates_termination_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    sup, diag = _make_supervisor(tmp_path)
    rec_bad = _make_rec("acq-a", "000000000021", LocalResponsibilityState.TERMINATING)
    rec_ok = _make_rec("acq-b", "000000000022", LocalResponsibilityState.TERMINATING)
    sup._records = {rec_bad.acquisition_id: rec_bad, rec_ok.acquisition_id: rec_ok}
    sup._pending_terms[rec_bad.acquisition_id] = ["dec-bad"]
    sup._pending_terms[rec_ok.acquisition_id] = ["dec-ok"]

    class _Out:
        status = "sigterm_sent"

    def fake_step(*args: Any, decision_id: str, **kwargs: Any) -> Any:
        if decision_id == "dec-bad":
            raise exc
        return _Out()

    monkeypatch.setattr(termination, "step_termination_signal", fake_step)

    res = sup.step_local_safety_path(_make_budget())
    assert res.signals_advanced == 1
    assert res.probed_count == 1
    assert "termination_action_failed" in _fault_codes(diag)
    assert rec_bad.acquisition_id not in sup._pending_terms
    assert sup._pending_terms[rec_ok.acquisition_id] == ["dec-ok"]


def test_supervisor_flush_committed_terms_isolates_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sup, diag = _make_supervisor(tmp_path)
    a_bad = kernel.AttemptId(kernel.TaskId("000000000031"), 1)
    a_ok = kernel.AttemptId(kernel.TaskId("000000000032"), 1)
    sup._committed_terms[(_PROJECT_ID, a_bad, "dec-bad")] = None
    sup._committed_terms[(_PROJECT_ID, a_ok, "dec-ok")] = None
    called: list[str] = []

    def fake_mark(*args: Any, decision_id: str, **kwargs: Any) -> Any:
        called.append(decision_id)
        if decision_id == "dec-bad":
            raise StorageError("storage_io_error", "write failed")
        return object()

    monkeypatch.setattr(termination, "mark_termination_shared_committed", fake_mark)

    deferred, exhausted = sup._flush_committed_terms(_make_budget())
    assert (deferred, exhausted) == (0, False)
    assert called == ["dec-bad", "dec-ok"]
    assert sup._committed_terms == {}
    assert "termination_commit_failed" in _fault_codes(diag)
