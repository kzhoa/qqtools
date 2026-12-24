"""Focused regression suite for Round-2 Runtime Audit findings #3, #10, #12, and #21."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import machine as _m
from qqtools.plugins.qexp.agent import sync_adapter as _sync
from qqtools.plugins.qexp.entry import runner as _entry_runner
from qqtools.plugins.qexp.execution import ports as _ports
from qqtools.plugins.qexp.execution import reconciliation as _rec
from qqtools.plugins.qexp.execution import runner as _runner
from qqtools.plugins.qexp.execution import supervisor as _sup
from qqtools.plugins.qexp.execution.evidence import read_exit, read_registration
from qqtools.plugins.qexp.execution.guardian import EX_CONFIG
from qqtools.plugins.qexp.execution.runner_port import (
    ConsumeLaunchResult,
    LaunchExecutionPayload,
    RunnerClaimantSeed,
    RunnerLaunchGatePort,
)
from qqtools.plugins.qexp.isolation import contracts as _iso
from qqtools.plugins.qexp.machine import responsibilities as _mr
from qqtools.plugins.qexp.storage import canonical_json_digest

_NOW = "2026-12-24T04:00:00Z"
_CAPS = (
    _k.PrincipalCapabilities.MUTATE_CAPACITY
    | _k.PrincipalCapabilities.OBSERVE
    | _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE
    | _k.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    | _k.PrincipalCapabilities.SEND_SIGNAL
    | _k.PrincipalCapabilities.CLEANUP_RECEIPT
)
_PROJ = _k.ProjectId("proj-audit-r2")
_TID = _k.TaskId("000000000001")
_ATT = _k.AttemptId(_TID, 1)
_ACQ = _k.AcquisitionId("acq-audit-r2-1")
_TX = _k.TxId("tx-audit-r2-1")
_LAUNCH = _k.LaunchId("launch-audit-r2-1")
_TOK = _k.FencingToken(1)
_RUNTIME = _k.RuntimeId("c" * 64)
_MACH = _k.MachineName("host-a")
_GEN = _k.Incarnation("gen-1")
_INST = _k.InstanceId("a" * 32)
_NONCE = _k.Nonce("b" * 32)
_DIGEST = _k.Digest(canonical_json_digest({"audit": "r2"}))


def _budget() -> _k.WorkBudget:
    return _k.WorkBudget(_k.WorkBudgetPolicy(), clock_ns=time.monotonic_ns)


def _setup_ledger(root: Path) -> tuple[_m.MachinePaths, _m.CapacityLedger]:
    paths = _m.MachinePaths(root, allow_volatile_for_test=True)
    paths.root.mkdir(parents=True, exist_ok=True)
    for d in (paths.responsibilities_dir, paths.evidence_dir, paths.locks_dir):
        d.mkdir(parents=True, exist_ok=True)
    ident = _m.MachineIdentity(paths).load_or_initialize()
    _m.AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id,
        registry_revision=_k.Revision(0),
        now_iso=_NOW,
    )
    ledger = _m.CapacityLedger(paths, runtime_id=ident.runtime_id)
    ledger.initialize_preemptible_lease_slot(capabilities=_CAPS)
    paths.gpu_policy_file.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "mode": "fixed",
                "allow_gpu_ids": [0],
                "revision": 1,
                "updated_at": _NOW,
            }
        ),
        encoding="utf-8",
    )
    ledger.run_cold_start_census(blocking=True)
    return paths, ledger


class _LedgerRespSink(_ports.ResponsibilitySink):
    def __init__(self, ledger: _m.CapacityLedger) -> None:
        self._ledger = ledger

    def read_census(self, *, max_records: int = 4096, blocking: bool = False):
        return self._ledger.read_census(max_records=max_records, blocking=blocking)

    def iter_responsibilities(self):
        return iter(self._ledger.list_responsibilities(blocking=False))

    def read_responsibility(self, acquisition_id: _k.AcquisitionId):
        return self._ledger.get_responsibility(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: _k.AcquisitionId,
        expected_rev: _k.ExpectedRevision,
        transition: _m.ResponsibilityTransition,
        *,
        capabilities: _k.PrincipalCapabilities,
        op_id: _k.OperationId,
    ):
        out = self._ledger.apply_transition(
            acquisition_id, expected_rev, transition, capabilities=capabilities, blocking=False
        )
        return _ports.TransitionAppliedImmediate(op_id, out)

    def poll_completed_transitions(self) -> tuple[_ports.CompletedTransitionEvent, ...]:
        return ()


class _RecordingSyncSink(_ports.ExecutionSyncSink):
    def __init__(self) -> None:
        self._seq = 0
        self.submitted: list[tuple[str, Any]] = []
        self.results: list[_ports.ExecutionSyncResult] = []
        self._inflight: dict[_ports.SyncOperationKey, _k.RequestId] = {}

    def _next_ticket(self, op_kind: str, req: Any) -> _ports.SyncTicket:
        self._seq += 1
        req_id = _k.RequestId(f"req-{self._seq}")
        key = _ports.sync_operation_key_for_request(req)
        self._inflight[key] = req_id
        self.submitted.append((op_kind, req))
        return _ports.SyncTicket(key=key, request_id=req_id, enqueued_at=_NOW)

    def submit_sync_running(self, req: _ports.SyncRunningRequest) -> _ports.SyncTicket:
        return self._next_ticket(req.sync_kind, req)

    def submit_close_unconsumed_launch(self, req: _ports.CloseUnconsumedLaunchRequest) -> _ports.SyncTicket:
        return self._next_ticket("close_unconsumed_launch", req)

    def submit_commit_termination_signal(self, req: _ports.CommitTerminationSignalRequest) -> _ports.SyncTicket:
        return self._next_ticket("commit_termination_signal", req)

    def submit_commit_terminal(self, req: _ports.CommitTerminalRequest) -> _ports.SyncTicket:
        return self._next_ticket("commit_terminal", req)

    def submit_observe_attempt(self, req: _ports.ObserveAttemptRequest) -> _ports.SyncTicket:
        return self._next_ticket("observe_attempt", req)

    def submit_ack_release_due(self, req: _ports.AckReleaseDueRequest) -> _ports.SyncTicket:
        return self._next_ticket("ack_release_due", req)

    def submit_reconcile_tx(self, req: _ports.ReconcileTxRequest) -> _ports.SyncTicket:
        return self._next_ticket("reconcile_tx", req)

    def push_result(self, key: _ports.SyncOperationKey, res: _ports.ExecutionSyncResult) -> None:
        self._inflight.pop(key, None)
        self.results.append(res)

    def poll_results(self, *, max_items: int = 64) -> Sequence[_ports.ExecutionSyncResult]:
        out = tuple(self.results[:max_items])
        self.results = self.results[max_items:]
        return out

    def inflight_keys(self) -> frozenset[_ports.SyncOperationKey]:
        return frozenset(self._inflight)


def _seed_may_have_sent(ledger: _m.CapacityLedger, shared_root: Path) -> None:
    res = ledger.reserve_provisional(
        _m.ProvisionalReserveRequest(
            project_id=_PROJ,
            shared_root=shared_root,
            machine_name=_MACH,
            binding_generation=_GEN,
            task_id=_TID,
            group_name=None,
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=1,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=_k.Revision(1),
            acquisition_id=_ACQ,
        ),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(res, _m.ReservedProvisional)
    out = ledger.commit_send_gate(
        _ACQ,
        _k.ExpectedRevision(_k.Revision(res.record.rev)),
        capabilities=_CAPS,
        tx_id=_TX,
        epoch=_k.Epoch(1),
        request_id=_k.RequestId("req-gate-1"),
        blocking=True,
    )
    assert isinstance(out, _m.SendGateCommitted)


# ---------------------------------------------------------------------------
# RT #3: Transient ReconcileTx failure must not trap MAY_HAVE_SENT capacity
# ---------------------------------------------------------------------------


def test_rt3_transient_reconcile_tx_retries_with_backoff_until_definitive(tmp_path: Path) -> None:
    paths, ledger = _setup_ledger(tmp_path / "machine")
    _seed_may_have_sent(ledger, tmp_path / "shared")
    now = [100.0]
    sync = _RecordingSyncSink()
    sup = _sup.AttemptSupervisor(
        machine_root=paths.root,
        instance_id=_INST,
        capabilities=_CAPS,
        responsibilities=_LedgerRespSink(ledger),
        sync_sink=sync,
        now_utc_fn=lambda: _NOW,
        monotonic_fn=lambda: now[0],
    )
    assert sup.cold_start_census(_budget()).census_complete

    # 1. Initial MAY_HAVE_SENT submits ReconcileTxRequest.
    step1 = sup.step_sync_and_reconcile(_budget())
    assert step1.sync_requests_submitted == 1
    assert len(sync.submitted) == 1
    req_kind, req1 = sync.submitted[0]
    assert req_kind == "reconcile_tx"
    assert req1.original_tx_id == _TX
    key1 = _ports.sync_operation_key_for_request(req1)
    req1_id = sync._inflight[key1]

    # 2. Transient _unknown_resolution (CURRENT + UNKNOWN + COMMITTED) must NOT permanently cache
    #    reconcile_* or release MAY_HAVE_SENT capacity, and must apply backoff.
    sync.push_result(
        key1,
        _ports.ExecutionSyncResult(
            request_id=req1_id,
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.UNKNOWN,
            subject_kind=_k.TxSubjectKind.COMMIT_CLAIM,
            decision_status=_k.TxDecisionStatus.COMMITTED,
        ),
    )
    step2 = sup.step_sync_and_reconcile(_budget())
    assert step2.sync_requests_submitted == 0
    rec = ledger.get_responsibility(_ACQ)
    assert rec is not None and rec.state is _m.LocalResponsibilityState.MAY_HAVE_SENT

    # 3. Advancing past backoff (0.5s for 1st failure) re-submits ReconcileTxRequest.
    now[0] += 0.6
    step3 = sup.step_sync_and_reconcile(_budget())
    assert step3.sync_requests_submitted == 1
    assert len(sync.submitted) == 2
    req2 = sync.submitted[1][1]
    assert req2.original_tx_id == _TX
    key2 = _ports.sync_operation_key_for_request(req2)
    req2_id = sync._inflight[key2]

    # 4. STALE_FENCED resolution also retries after backoff (1.0s for 2nd failure).
    sync.push_result(
        key2,
        _ports.ExecutionSyncResult(
            request_id=req2_id,
            authority_status=_k.AuthorityStatus.STALE_FENCED,
            effect_status=_k.EffectStatus.UNKNOWN,
            subject_kind=_k.TxSubjectKind.COMMIT_CLAIM,
            decision_status=_k.TxDecisionStatus.COMMITTED,
        ),
    )
    assert sup.step_sync_and_reconcile(_budget()).sync_requests_submitted == 0
    now[0] += 0.6  # Still < 1.0s
    assert sup.step_sync_and_reconcile(_budget()).sync_requests_submitted == 0
    now[0] += 0.5  # Now >= 1.0s
    step4 = sup.step_sync_and_reconcile(_budget())
    assert step4.sync_requests_submitted == 1
    req3 = sync.submitted[2][1]
    key3 = _ports.sync_operation_key_for_request(req3)
    req3_id = sync._inflight[key3]

    # 5. Definitive CURRENT + PROVEN_NO_EFFECT + SEALED_REJECTED unlinks MAY_HAVE_SENT cleanly.
    sync.push_result(
        key3,
        _ports.ExecutionSyncResult(
            request_id=req3_id,
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
            subject_kind=_k.TxSubjectKind.COMMIT_CLAIM,
            decision_status=_k.TxDecisionStatus.SEALED_REJECTED,
        ),
    )
    step5 = sup.step_sync_and_reconcile(_budget())
    assert step5.transitions_submitted == 1
    assert ledger.get_responsibility(_ACQ) is None


# ---------------------------------------------------------------------------
# RT #10: Lost/conflicting terminal & ack_release_due + EXIT_AWAITING_SHARED refresh
# ---------------------------------------------------------------------------


def _make_exit_awaiting_record(*, signal_val: int | None = None) -> _mr.LocalResponsibilityRecord:
    return _mr.LocalResponsibilityRecord(
        schema_version=_mr.RESPONSIBILITY_SCHEMA_VERSION,
        acquisition_id=_ACQ,
        state=_mr.LocalResponsibilityState.EXIT_AWAITING_SHARED,
        capacity_held=False,
        identity=_mr.ResponsibilityIdentity(
            runtime_id=_RUNTIME,
            project_id=_PROJ,
            binding_generation=_GEN,
            task_id=_TID,
            attempt_id=_ATT,
            attempt_number=1,
            fencing_token=_TOK,
            shared_root="/tmp/shared",
            machine_name=_MACH,
            group_name=None,
        ),
        resources=_mr.ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=1,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=_mr.ResponsibilitySendGate(
            tx_id=_TX,
            executor_epoch=_k.Epoch(1),
            request_id=_k.RequestId("req-gate-1"),
            committed_at=_NOW,
        ),
        execution=_mr.ResponsibilityExecution(
            launch_id=_LAUNCH,
            local_exited_at=_NOW,
            local_exit_proof={
                "exit_digest": _DIGEST.value,
                "observed_exit_code": 0 if signal_val is None else 128 + signal_val,
                "signal": signal_val,
            },
        ),
        settlement=_mr.ResponsibilitySettlement(),
        cleanup_receipt=None,
        rev=4,
        created_at=_NOW,
        updated_at=_NOW,
    )


class _MemRespSink(_ports.ResponsibilitySink):
    def __init__(self, records: list[_mr.LocalResponsibilityRecord]) -> None:
        self.records = {r.acquisition_id: r for r in records}

    def read_census(self, *, max_records: int = 4096, blocking: bool = False):
        recs = tuple(self.records.values())[:max_records]
        return _mr.CensusSnapshot(
            records=recs,
            summary=_mr.CensusSummary(
                census_complete=True,
                total_records=len(recs),
                hot_count=0,
                drain_shared_count=len(recs),
                cleanup_count=0,
                corrupt_files=(),
                backpressure_active=False,
                capacity_uncertain=False,
            ),
            occupancy=_mr.OccupancySnapshot(
                held_gpu_ids=frozenset(),
                held_cpu_slots=0,
                held_record_count=0,
                drain_shared_count=len(recs),
                cleanup_count=0,
                total_record_count=len(recs),
                backpressure_active=False,
                capacity_uncertain=False,
                census_complete=True,
            ),
        )

    def iter_responsibilities(self):
        return iter(list(self.records.values()))

    def read_responsibility(self, acquisition_id: _k.AcquisitionId):
        return self.records.get(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: _k.AcquisitionId,
        expected_rev: _k.ExpectedRevision,
        transition: _mr.ResponsibilityTransition,
        *,
        capabilities: _k.PrincipalCapabilities,
        op_id: _k.OperationId,
    ):
        cur = self.records.get(acquisition_id)
        if cur is None:
            return _ports.TransitionAppliedImmediate(op_id, _mr.TransitionNotFound(acquisition_id))
        out = _mr.validate_and_apply_transition(cur, transition, capabilities=capabilities, updated_at=_NOW)
        if out is None:
            self.records.pop(acquisition_id, None)
            return _ports.TransitionAppliedImmediate(op_id, _mr.RecordUnlinked(acquisition_id))
        self.records[acquisition_id] = out
        return _ports.TransitionAppliedImmediate(op_id, _mr.TransitionApplied(out))

    def poll_completed_transitions(self) -> tuple[_ports.CompletedTransitionEvent, ...]:
        return ()


def test_rt10_lost_or_rejected_terminal_and_ack_invalidate_obs_and_refresh(tmp_path: Path) -> None:
    rec = _make_exit_awaiting_record()
    now = [200.0]
    sync = _RecordingSyncSink()
    sup = _sup.AttemptSupervisor(
        machine_root=tmp_path / "machine",
        instance_id=_INST,
        capabilities=_CAPS,
        responsibilities=_MemRespSink([rec]),
        sync_sink=sync,
        live_observation_ttl_seconds=10.0,
        now_utc_fn=lambda: _NOW,
        monotonic_fn=lambda: now[0],
    )
    assert sup.cold_start_census(_budget()).census_complete

    # 1. Initial EXIT_AWAITING_SHARED observes attempt.
    assert sup.step_sync_and_reconcile(_budget()).sync_requests_submitted == 1
    assert sync.submitted[-1][0] == "observe_attempt"
    obs_key = _ports.sync_operation_key_for_request(sync.submitted[-1][1])
    obs_req_id = sync._inflight[obs_key]

    # Observation shows release_due -> next tick emits AckReleaseDueRequest.
    sync.push_result(
        obs_key,
        _ports.ExecutionSyncResult(
            request_id=obs_req_id,
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.COMMITTED,
            payload=MappingProxyType(
                {
                    "verdict": _k.ProofVerdict.VERIFIED.value,
                    "scope_kind": "attempt",
                    "attempt_status": "running",
                    "release_due": {
                        "effect_id": "eff-rel-1",
                        "project_id": _PROJ.value,
                        "task_id": _TID.value,
                        "attempt_id": _ATT.value,
                        "acquisition_id": _ACQ.value,
                        "fencing_token": _TOK.value,
                    },
                }
            ),
        ),
    )
    assert sup.step_sync_and_reconcile(_budget()).sync_requests_submitted == 1
    assert sync.submitted[-1][0] == "ack_release_due"
    ack_req = sync.submitted[-1][1]
    assert ack_req.release_due_effect_id == "eff-rel-1"
    ack_key = _ports.sync_operation_key_for_request(ack_req)
    ack_req_id = sync._inflight[ack_key]

    # 2. Lost ack_release_due response (CURRENT + UNKNOWN) invalidates observed=True -> re-observes!
    sync.push_result(
        ack_key,
        _ports.ExecutionSyncResult(
            request_id=ack_req_id,
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.UNKNOWN,
        ),
    )
    assert sup.step_sync_and_reconcile(_budget()).sync_requests_submitted == 1
    assert sync.submitted[-1][0] == "observe_attempt"
    obs_key2 = _ports.sync_operation_key_for_request(sync.submitted[-1][1])
    obs_req_id2 = sync._inflight[obs_key2]

    # 3. Fresh observation shows no release_due -> emits CommitTerminalRequest.
    sync.push_result(
        obs_key2,
        _ports.ExecutionSyncResult(
            request_id=obs_req_id2,
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.COMMITTED,
            payload=MappingProxyType(
                {
                    "verdict": _k.ProofVerdict.VERIFIED.value,
                    "scope_kind": "attempt",
                    "attempt_status": "running",
                }
            ),
        ),
    )
    assert sup.step_sync_and_reconcile(_budget()).sync_requests_submitted == 1
    assert sync.submitted[-1][0] == "commit_terminal"
    term_key = _ports.sync_operation_key_for_request(sync.submitted[-1][1])
    term_req_id = sync._inflight[term_key]

    # 4. Conflicting SEALED_REJECTED on commit_terminal invalidates observed=True -> re-observes!
    sync.push_result(
        term_key,
        _ports.ExecutionSyncResult(
            request_id=term_req_id,
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
            decision_status=_k.TxDecisionStatus.SEALED_REJECTED,
        ),
    )
    assert sup.step_sync_and_reconcile(_budget()).sync_requests_submitted == 1
    assert sync.submitted[-1][0] == "observe_attempt"


def test_rt10_and_rt21_sync_adapter_forwards_release_due_effect_id_and_signal() -> None:
    submitted_reqs: list[_iso.PortRequest[Any]] = []
    ctx = _sync.BindingContext(
        binding_key=_iso.BindingKey(_RUNTIME, _PROJ, _GEN),
        canonical_shared_root="/tmp/shared",
        registry_revision=_k.Revision(1),
        binding_enabled=True,
    )

    class _FakePort:
        def submit(self, req: _iso.PortRequest[Any]) -> None:
            submitted_reqs.append(req)

    adapter = _sync.AgentExecutionSyncSink(
        port=_FakePort(),  # type: ignore[arg-type]
        binding_resolver=lambda _proj: ctx,
    )

    ack_req = _ports.AckReleaseDueRequest(
        project_id=_PROJ,
        task_id=_TID,
        attempt_id=_ATT,
        acquisition_id=_ACQ,
        fencing_token=_TOK,
        release_due_effect_id="eff-ack-99",
        transition_digest=_DIGEST,
    )
    adapter.submit_ack_release_due(ack_req)
    ack_payload = submitted_reqs[-1].payload
    assert isinstance(ack_payload, _iso.CommitTerminalAttemptRequestPayload)
    assert ack_payload.mode == "ack_release_due"
    assert ack_payload.release_due_effect_id == "eff-ack-99"
    assert ack_payload.signal is None

    sig_term_req = _ports.CommitTerminalRequest(
        project_id=_PROJ,
        task_id=_TID,
        attempt_id=_ATT,
        acquisition_id=_ACQ,
        fencing_token=_TOK,
        transition_digest=_DIGEST,
        exit_code=137,
        terminal_status="failed",
        terminated_at=_NOW,
        release_due_effect_id="eff-term-42",
        signal=int(signal.SIGKILL),
    )
    adapter.submit_commit_terminal(sig_term_req)
    term_payload = submitted_reqs[-1].payload
    assert isinstance(term_payload, _iso.CommitTerminalAttemptRequestPayload)
    assert term_payload.mode == "active_terminal"
    assert term_payload.release_due_effect_id == "eff-term-42"
    assert term_payload.signal == int(signal.SIGKILL)

    normal_term_req = _ports.CommitTerminalRequest(
        project_id=_PROJ,
        task_id=_TID,
        attempt_id=_ATT,
        acquisition_id=_ACQ,
        fencing_token=_TOK,
        transition_digest=_DIGEST,
        exit_code=0,
        terminal_status="succeeded",
        terminated_at=_NOW,
    )
    adapter.submit_commit_terminal(normal_term_req)
    normal_payload = submitted_reqs[-1].payload
    assert normal_payload.signal is None
    assert normal_payload.release_due_effect_id is None


# ---------------------------------------------------------------------------
# RT #12: Missing execution working_directory yields EX_CONFIG, not LAUNCH_UNVERIFIABLE
# ---------------------------------------------------------------------------


class _StaticGatePort(RunnerLaunchGatePort):
    def __init__(self, payload: LaunchExecutionPayload) -> None:
        self._payload = payload

    def consume_launch(self, claimant: _k.LaunchClaimant) -> ConsumeLaunchResult:
        return ConsumeLaunchResult(
            status=_k.ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=self._payload,
            winner_proof={"cell_incarnation": "c1", "rev": 1, "tx_id": "t1", "commit_nonce": "1" * 32},
        )

    def load_task_env(self, task_id: _k.TaskId, submission_op_id: _k.OperationId | None) -> Mapping[str, Any] | None:
        return None

    def prepare_progress_env(
        self, payload: LaunchExecutionPayload, *, wrapper_start_ticks: int
    ) -> Mapping[str, str] | None:
        return None


def _make_seed() -> RunnerClaimantSeed:
    return RunnerClaimantSeed(
        runtime_id=_RUNTIME,
        project_id=_PROJ,
        binding_gen=_GEN,
        acquisition_id=_ACQ,
        task_id=_TID,
        attempt_id=_ATT,
        attempt_number=1,
        fencing_token=_TOK,
        launch_id=_LAUNCH,
    )


def test_rt12_missing_working_directory_exits_ex_config_with_registration_and_exit(tmp_path: Path) -> None:
    for label, builder in (
        ("default_guardian", None),
        ("entry_builder", _entry_runner.build_guardian_argv),
    ):
        m_root = tmp_path / label
        m_root.mkdir()
        missing_wd = m_root / "does-not-exist"
        log_path = m_root / "logs" / "attempt.log"
        payload = LaunchExecutionPayload(
            project_id=_PROJ,
            task_id=_TID,
            attempt_id=_ATT,
            attempt_number=1,
            acquisition_id=_ACQ,
            fencing_token=_TOK,
            launch_id=_LAUNCH,
            machine_name=_MACH,
            group_name=None,
            command=(sys.executable, "-c", "print('should-not-run')"),
            working_directory=str(missing_wd),
            assigned_gpus=(),
            is_cpu_only=True,
            submission_op_id=None,
            shared_log_path=log_path,
        )
        outcome = _runner.run_attempt(
            machine_root=m_root,
            seed=_make_seed(),
            gate_port=_StaticGatePort(payload),
            runner_nonce=_NONCE,
            guardian_command_builder=builder,
            base_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
        )
        assert outcome.status == "completed", label
        assert outcome.exit_code == EX_CONFIG, label
        assert outcome.registration_written is True, label
        assert outcome.exit_written is True, label
        assert read_registration(m_root, _PROJ, _ATT) is not None, label
        ex = read_exit(m_root, _PROJ, _ATT)
        assert ex is not None and ex.observed_exit_code == EX_CONFIG, label


def test_rt12_valid_working_directory_runs_child_in_payload_working_directory(tmp_path: Path) -> None:
    m_root = tmp_path / "machine"
    m_root.mkdir()
    work_dir = tmp_path / "workspace"
    work_dir.mkdir()
    cwd_out = tmp_path / "observed_cwd.txt"
    payload = LaunchExecutionPayload(
        project_id=_PROJ,
        task_id=_TID,
        attempt_id=_ATT,
        attempt_number=1,
        acquisition_id=_ACQ,
        fencing_token=_TOK,
        launch_id=_LAUNCH,
        machine_name=_MACH,
        group_name=None,
        command=(
            sys.executable,
            "-c",
            "import os, sys; from pathlib import Path; Path(sys.argv[1]).write_text(os.getcwd(), encoding='utf-8')",
            str(cwd_out),
        ),
        working_directory=str(work_dir),
        assigned_gpus=(),
        is_cpu_only=True,
        submission_op_id=None,
        shared_log_path=m_root / "logs" / "attempt.log",
    )
    outcome = _runner.run_attempt(
        machine_root=m_root,
        seed=_make_seed(),
        gate_port=_StaticGatePort(payload),
        runner_nonce=_NONCE,
        guardian_command_builder=None,
        base_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )
    assert outcome.status == "completed"
    assert outcome.exit_code == 0
    assert cwd_out.read_text(encoding="utf-8") == str(work_dir)


def test_m5_child_working_directory_flag_does_not_suppress_guardian_cwd(tmp_path: Path) -> None:
    m_root = tmp_path / "machine"
    m_root.mkdir()
    work_dir = tmp_path / "workspace"
    work_dir.mkdir()
    cwd_out = tmp_path / "observed_cwd.txt"
    payload = LaunchExecutionPayload(
        project_id=_PROJ,
        task_id=_TID,
        attempt_id=_ATT,
        attempt_number=1,
        acquisition_id=_ACQ,
        fencing_token=_TOK,
        launch_id=_LAUNCH,
        machine_name=_MACH,
        group_name=None,
        command=(
            sys.executable,
            "-c",
            (
                "import os, sys; from pathlib import Path; "
                "assert sys.argv[2:] == ['--working-directory', '/data']; "
                "Path(sys.argv[1]).write_text(os.getcwd(), encoding='utf-8')"
            ),
            str(cwd_out),
            "--working-directory",
            "/data",
        ),
        working_directory=str(work_dir),
        assigned_gpus=(),
        is_cpu_only=True,
        submission_op_id=None,
        shared_log_path=m_root / "logs" / "attempt.log",
    )
    outcome = _runner.run_attempt(
        machine_root=m_root,
        seed=_make_seed(),
        gate_port=_StaticGatePort(payload),
        runner_nonce=_NONCE,
        guardian_command_builder=_entry_runner.build_guardian_argv,
        base_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )
    assert outcome.status == "completed"
    assert outcome.exit_code == 0
    assert cwd_out.read_text(encoding="utf-8") == str(work_dir)


# ---------------------------------------------------------------------------
# RT #21: Reconciliation propagates guardian signal evidence to CommitTerminalRequest
# ---------------------------------------------------------------------------


def test_rt21_reconciliation_propagates_signal_from_local_exit_proof() -> None:
    rec = _make_exit_awaiting_record(signal_val=9)
    obs = _rec.SharedAttemptObservation(observed=True, attempt_status="running")
    plan = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_CAPS,
        now_utc=_NOW,
    )
    assert len(plan.actions) == 1
    assert isinstance(plan.actions[0], _rec.SubmitSharedSync)
    req = plan.actions[0].request
    assert isinstance(req, _ports.CommitTerminalRequest)
    assert req.signal == 9
