"""P0 fault-injection invariants for execution launch gate, runner, and guardian isolation.

Exercises real Linux subprocesses, real ``/proc`` inspection, real
``LockHierarchy`` locks, real POSIX signals (``SIGSTOP``/``SIGCONT``/``SIGTERM``/
``SIGKILL``), real Format-7 ``ProjectStore``, and real ``CapacityLedger`` with
zero mock substitutes for processes, locks, signals, or filesystem state.
"""

from __future__ import annotations

import os
import pwd
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, machine, project, storage
from qqtools.plugins.qexp.execution import (
    AttemptSupervisor,
    ExitRecord,
    LaunchAbortedRecord,
    LocalAttemptControlLockRank,
    LocalLaunchGateLockRank,
    ProbeVerdict,
    SharedCommitmentState,
    TerminationState,
    attempt_evidence_dir,
    compute_termination_decision_id,
    create_or_load_termination_decision,
    current_process_identity_parts,
    list_termination_decisions,
    mark_termination_shared_committed,
    probe_process_group,
    probe_wrapper_process,
    read_exit,
    read_intent_pending,
    read_launch_aborted,
    read_launch_intent,
    read_registration,
    read_termination_decision,
    step_termination_signal,
    termination_decision_path,
)
from qqtools.plugins.qexp.execution.errors import ExecutionReasonCode
from qqtools.plugins.qexp.execution.launch_gate import launch_gate_lock_key
from qqtools.plugins.qexp.execution.ports import (
    AckReleaseDueRequest,
    CloseUnconsumedLaunchRequest,
    CommitTerminalRequest,
    CommitTerminationSignalRequest,
    CompletedTransitionEvent,
    ExecutionSyncResult,
    ObserveAttemptRequest,
    ReconcileTxRequest,
    SyncOperationKey,
    SyncRunningRequest,
    SyncTicket,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
    TransitionSubmitOutcome,
)
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import ConsumeLaunchResult, RunnerClaimantSeed
from qqtools.plugins.qexp.execution.termination import attempt_control_lock_key
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    AuthorityStatus,
    BootId,
    ClockObservation,
    ClockProviderKind,
    ConsumeLaunchStatus,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    BusyLockYield,
    CapacityLedger,
    CensusSnapshot,
    IdentityReplacementStore,
    LocalAdmissionLockRank,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MachineConfigStore,
    MachinePaths,
    MarkClaimCommitted,
    MarkLaunchAuthorized,
    ProvisionalReserveRequest,
    RecordUnlinked,
    ReservedProvisional,
    ResponsibilityTransition,
    SendGateCommitted,
    TransitionApplied,
    TransitionNotFound,
)
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CommitClaimRequest,
    CommitHistoricalTerminalRequest,
    CommitTerminationRequest,
    DomainEvent,
    ProjectStore,
    RegisterMachineRequest,
    SubmissionItemInput,
    SubmissionRequest,
    SupersedeRequest,
    TaskActiveClaim,
    TaskCurrentAttempt,
    TaskUpsertedEvent,
    TxDecisionRecord,
)
from qqtools.plugins.qexp.project import CloseUnconsumedLaunchRequest as ProjectCloseUnconsumedLaunchRequest
from qqtools.plugins.qexp.project import CommitTerminalRequest as ProjectCommitTerminalRequest
from qqtools.plugins.qexp.project import SyncRunningRequest as ProjectSyncRunningRequest
from qqtools.plugins.qexp.storage.codec import canonical_json_bytes, canonical_json_digest
from qqtools.plugins.qexp.storage.locks import LockHierarchy, assert_lock_stack_empty
from qqtools.plugins.qexp.storage.os_env import observe_process_identity
from qqtools.plugins.qexp.storage.store import DurableStore, atomic_replace_json, read_json_limited

SRC_ROOT = Path(__file__).parents[4] / "src"

_MACHINE_NAME = MachineName("gpu-node-p0b")
_INSTANCE_ID = InstanceId("1" * 32)
_SEED_HEX = "a" * 64
_EPOCH = Epoch(1)
_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)
_RUNNER_CAPS = effective_capabilities(PrincipalKind.RUNNER)
_CLI_CAPS = effective_capabilities(PrincipalKind.CLI)
_PUBLISH_ONLY_CAPS = PrincipalCapabilities.PUBLISH_EXECUTION_STATE
_S = LocalResponsibilityState


# ---------------------------------------------------------------------------
# Generic helpers (strict codec, clocks, process lifecycle cleanup)
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _fmt_utc_sec(dt: datetime) -> str:
    return kernel.format_utc_seconds(dt)


def _clock_obs(dt: datetime, boot_id: BootId) -> ClockObservation:
    return ClockObservation(
        observation_id=f"obs-{secrets.token_hex(4)}",
        provider=ClockProviderKind.CHRONY,
        observed_at=dt,
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=0.0001,
        provider_margin_seconds=0.001,
    )


def _make_budget(*, items: int = 64, ops: int = 512, ms: int = 10_000) -> WorkBudget:
    policy = WorkBudgetPolicy(
        items_limit=items,
        operations_limit=ops,
        soft_deadline_ms=ms,
        initial_batch_size=min(4, items),
    )
    return WorkBudget(policy, clock_ns=time.monotonic_ns)


def _wait_until(
    predicate: Callable[[], Any],
    *,
    timeout_s: float = 10.0,
    interval_s: float = 0.015,
    msg: str = "condition timed out",
) -> Any:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        val = predicate()
        if val:
            return val
        time.sleep(interval_s)
    raise AssertionError(f"{msg} (timeout={timeout_s}s)")


def _read_json_strict(path: Path) -> Any:
    return read_json_limited(path, max_bytes=65_536, record_type=path.name)


def _write_json_strict(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_replace_json(path, value, max_bytes=65_536, mode=0o644)


def _read_proc_state_char(pid: int) -> str | None:
    obs = observe_process_identity(pid)
    if obs.state != "present" or obs.stat is None:
        return None
    return obs.stat.state_char


def _is_alive_non_zombie(pid: int) -> bool:
    ch = _read_proc_state_char(pid)
    return ch is not None and ch not in ("Z", "X", "x")


def _kill_and_reap(proc: subprocess.Popen[Any], *, pgid: int | None = None) -> None:
    target_pgid = pgid if pgid is not None else proc.pid
    if proc.poll() is None:
        try:
            os.kill(proc.pid, signal.SIGCONT)
        except OSError:
            pass
    try:
        os.killpg(target_pgid, signal.SIGKILL)
    except OSError:
        pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _kill_pgid_if_alive(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def _spawn_real_runner_subprocess(
    *,
    src_root: Path,
    shared_root: Path,
    machine_root: Path,
    seed: RunnerClaimantSeed,
    runner_nonce: Nonce,
    shared_log_path: Path,
    working_directory: Path,
    runtime_id: RuntimeId,
    registration_generation: Incarnation,
    mode: str = "real",
    control_dir: Path | None = None,
    runner_tag: str = "r1",
    tamper_task_env: bool = False,
    use_default_guardian: bool = False,
) -> subprocess.Popen[str]:
    """Spawn a real detached ``python -I`` runner invoking ``run_attempt`` on a real ``ProjectStore``."""
    cfg: dict[str, Any] = {
        "src_root": str(src_root),
        "shared_root": str(shared_root),
        "machine_root": str(machine_root),
        "project_id": seed.project_id.value,
        "task_id": seed.task_id.value,
        "attempt_number": seed.attempt_number,
        "acquisition_id": seed.acquisition_id.value,
        "binding_gen": seed.binding_gen.value,
        "fencing_token": seed.fencing_token.value,
        "launch_id": seed.launch_id.value,
        "runner_nonce": runner_nonce.value,
        "runtime_id": runtime_id.value,
        "registration_generation": registration_generation.value,
        "machine_name": _MACHINE_NAME.value,
        "shared_log_path": str(shared_log_path),
        "working_directory": str(working_directory),
        "mode": mode,
        "control_dir": "" if control_dir is None else str(control_dir),
        "runner_tag": runner_tag,
        "tamper_task_env": tamper_task_env,
        "use_default_guardian": use_default_guardian,
    }
    cfg_raw = canonical_json_bytes(cfg, record_type="runner_cfg").decode("utf-8")
    script = r"""
import os, sys, time
from pathlib import Path

raw_cfg = sys.argv[1]
src_root = sys.argv[2]
sys.path.insert(0, src_root)

from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import (
    ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,
    LaunchId, MachineName, Nonce, OperationId, PrincipalKind, ProjectId,
    ReasonRef, RuntimeId, TaskId, VerifiedActor, effective_capabilities,
)
from qqtools.plugins.qexp.project import ProjectStore
from qqtools.plugins.qexp.storage.codec import StrictJsonCodec
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty
from qqtools.plugins.qexp.storage.store import DurableStore, atomic_replace_json

cfg = StrictJsonCodec(max_depth=16).decode_bytes(raw_cfg.encode("utf-8"), max_bytes=65_536, record_type="cfg")
shared_root = Path(cfg["shared_root"])
machine_root = Path(cfg["machine_root"])
ctrl_dir = Path(cfg["control_dir"]) if cfg["control_dir"] else None
tag = cfg["runner_tag"]
mode = cfg["mode"]

task_id = TaskId(cfg["task_id"])
attempt_id = AttemptId(task_id, cfg["attempt_number"])
project_id = ProjectId(cfg["project_id"])
runtime_id = RuntimeId(cfg["runtime_id"])
binding_gen = Incarnation(cfg["binding_gen"])
acq_id = AcquisitionId(cfg["acquisition_id"])
fencing_token = FencingToken(cfg["fencing_token"])
launch_id = LaunchId(cfg["launch_id"])
runner_nonce = Nonce(cfg["runner_nonce"])
machine_name = MachineName(cfg["machine_name"])
reg_gen = Incarnation(cfg["registration_generation"])

seed = RunnerClaimantSeed(
    runtime_id=runtime_id,
    project_id=project_id,
    binding_gen=binding_gen,
    acquisition_id=acq_id,
    task_id=task_id,
    attempt_id=attempt_id,
    attempt_number=cfg["attempt_number"],
    fencing_token=fencing_token,
    launch_id=launch_id,
)

store = ProjectStore(shared_root, storage=DurableStore(), require_class_a_for_multiwriter=False)
runner_actor = VerifiedActor(
    principal=PrincipalKind.RUNNER,
    machine_name=machine_name,
    capabilities=effective_capabilities(PrincipalKind.RUNNER),
)

def _write_marker(name, data):
    if ctrl_dir is not None:
        ctrl_dir.mkdir(parents=True, exist_ok=True)
        atomic_replace_json(ctrl_dir / name, data, max_bytes=65_536, mode=0o644)

def _wait_file(name, timeout_s=30.0):
    if ctrl_dir is None:
        return
    target = ctrl_dir / name
    deadline = time.monotonic() + timeout_s
    while not target.exists() and time.monotonic() < deadline:
        time.sleep(0.01)

def _build_payload(task_agg):
    if task_agg.spec_ref.inline_spec is not None:
        spec = task_agg.spec_ref.inline_spec
    elif task_agg.spec_ref.blob_ref is not None:
        spec = store.reader.read_blob(task_agg.spec_ref.blob_ref)
    else:
        raise RuntimeError("task spec_ref has neither inline_spec nor blob_ref")
    cmd = tuple(spec["command"])
    gpus = tuple(task_agg.active_claim.assigned_gpus) if task_agg.active_claim is not None else ()
    return LaunchExecutionPayload(
        project_id=project_id,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=cfg["attempt_number"],
        acquisition_id=acq_id,
        fencing_token=fencing_token,
        launch_id=launch_id,
        machine_name=machine_name,
        group_name=task_agg.group_name,
        command=cmd,
        working_directory=cfg["working_directory"],
        assigned_gpus=gpus,
        is_cpu_only=(len(gpus) == 0),
        submission_op_id=task_agg.submission_op_id,
        shared_log_path=Path(cfg["shared_log_path"]),
    )

class RealPort:
    def consume_launch(self, claimant):
        assert_lock_stack_empty()
        if mode == "wait_after_pending":
            _write_marker(f"after_pending_{tag}.json", {"pid": os.getpid(), "nonce": claimant.runner_nonce.value})
            _wait_file(f"release_after_pending_{tag}")
        elif mode == "wait_at_start_barrier":
            _write_marker(f"ready_{tag}.json", {"pid": os.getpid()})
            _wait_file("go_race")

        out = store.consume_launch(claimant, actor=runner_actor)
        _write_marker(
            f"consume_{tag}.json",
            {"pid": os.getpid(), "nonce": claimant.runner_nonce.value, "status": out.status.value},
        )
        if mode == "real_then_lost_reply":
            return ConsumeLaunchResult(
                status=ConsumeLaunchStatus.UNKNOWN,
                reason=ReasonRef("execution", "simulated_lost_consume_reply"),
            )
        if mode == "real_then_hold_before_intent":
            _write_marker(
                f"after_consume_{tag}.json",
                {"pid": os.getpid(), "nonce": claimant.runner_nonce.value, "status": out.status.value},
            )
            _wait_file(f"release_after_consume_{tag}")
        if out.status is ConsumeLaunchStatus.FIRST_GRANTED:
            task_agg = out.task or store.reader.read_task(task_id, ensure_durable=True)
            assert task_agg is not None
            return ConsumeLaunchResult(
                status=ConsumeLaunchStatus.FIRST_GRANTED,
                claimant=out.winner_claimant,
                payload=_build_payload(task_agg),
                winner_proof=dict(out.winner_proof or {}),
            )
        if out.status is ConsumeLaunchStatus.ALREADY_CONSUMED:
            return ConsumeLaunchResult(
                status=ConsumeLaunchStatus.ALREADY_CONSUMED,
                claimant=out.winner_claimant,
                reason=out.reason,
            )
        if out.status is ConsumeLaunchStatus.REVOKED:
            return ConsumeLaunchResult(
                status=ConsumeLaunchStatus.REVOKED,
                revocation_proof=dict(out.revocation_proof or {}),
                reason=out.reason,
            )
        return ConsumeLaunchResult(status=ConsumeLaunchStatus.UNKNOWN, reason=out.reason)

    def load_task_env(self, tid, op_id):
        assert_lock_stack_empty()
        if cfg["tamper_task_env"]:
            return {
                "schema_version": 2,
                "env_digest": "0" * 64,
                "submitting_runtime_id": runtime_id.value,
                "captured_present": {},
                "captured_unset": [],
                "tasks": [{"task_id": tid.value, "inherit_mode": "auto", "explicit_env": {}}],
            }
        # NOTE: L1 ProjectTruthReader.read_task_env(task_id, *, ensure_durable=False) returns
        # kernel.TaskEnvSpec (not the 6-key operation-level v2 task_env_doc expected by execution/env.py).
        # Wrap the real TaskEnvSpec in the canonical v2 envelope until L1/L4 align the contract.
        from qqtools.plugins.qexp.storage.codec import canonical_json_digest
        spec = store.reader.read_task_env(tid, ensure_durable=True)
        if spec is None:
            return None
        body = {
            "schema_version": 2,
            "submitting_runtime_id": runtime_id.value,
            "captured_present": {},
            "captured_unset": [],
            "tasks": [
                {
                    "task_id": tid.value,
                    "inherit_mode": spec.inherit_mode,
                    "explicit_env": dict(spec.explicit_env),
                }
            ],
        }
        return {**body, "env_digest": canonical_json_digest(body)}

    def prepare_progress_env(self, payload, *, wrapper_start_ticks):
        assert_lock_stack_empty()
        return None

def _guardian_builder(command, expected_runner_pid, fail_closed_reason):
    if mode == "hold_after_intent":
        _write_marker("after_intent.json", {"pid": os.getpid(), "expected_runner_pid": expected_runner_pid})
        _wait_file("release_after_intent")
    if fail_closed_reason is not None:
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from qqtools.plugins.qexp.execution.guardian import run_guardian_fail_closed; "
            "raise SystemExit(run_guardian_fail_closed(sys.argv[2], expected_runner_pid=int(sys.argv[3])))"
        )
        return (sys.executable, "-I", "-c", code, src_root, fail_closed_reason, str(expected_runner_pid))
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        "raise SystemExit(run_guardian(sys.argv[3:], expected_runner_pid=int(sys.argv[2])))"
    )
    return (sys.executable, "-I", "-c", code, src_root, str(expected_runner_pid), *command)

outcome = run_attempt(
    machine_root=machine_root,
    seed=seed,
    gate_port=RealPort(),
    runner_nonce=runner_nonce,
    guardian_command_builder=None if cfg["use_default_guardian"] else _guardian_builder,
)
_write_marker(
    f"outcome_{tag}.json",
    {
        "status": outcome.status,
        "exit_code": outcome.exit_code,
        "runner_nonce": outcome.runner_nonce.value,
        "registration_written": outcome.registration_written,
        "exit_written": outcome.exit_written,
        "reason_code": None if outcome.reason is None else outcome.reason.code,
    },
)
raise SystemExit(outcome.exit_code)
"""
    return subprocess.Popen(
        [sys.executable, "-I", "-c", script, cfg_raw, str(src_root)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        close_fds=True,
    )


# ---------------------------------------------------------------------------
# Real adapters bridging AttemptSupervisor <-> CapacityLedger & ProjectStore
# ---------------------------------------------------------------------------


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[DomainEvent] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.events.extend(events)


class _RealResponsibilitySink:
    """Exact 5-method ResponsibilitySink backed directly by real ``CapacityLedger``."""

    def __init__(self, ledger: CapacityLedger) -> None:
        self._ledger = ledger
        self.transitions: list[tuple[AcquisitionId, ResponsibilityTransition, PrincipalCapabilities]] = []

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> CensusSnapshot | machine.BusyLockYield:
        return self._ledger.read_census(max_records=max_records, blocking=blocking)

    def iter_responsibilities(self) -> Iterator[LocalResponsibilityRecord] | machine.BusyLockYield:
        return self._ledger.list_responsibilities(blocking=False)

    def read_responsibility(self, acquisition_id: AcquisitionId) -> LocalResponsibilityRecord | None:
        return self._ledger.get_responsibility(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        transition: ResponsibilityTransition,
        *,
        capabilities: PrincipalCapabilities,
        op_id: OperationId,
        request_id: RequestId | None = None,
    ) -> TransitionSubmitOutcome:
        del request_id
        self.transitions.append((acquisition_id, transition, capabilities))
        out = self._ledger.apply_transition(
            acquisition_id,
            expected_rev,
            transition,
            capabilities=capabilities,
            blocking=False,
        )
        if isinstance(out, BusyLockYield):
            return TransitionRejectedImmediate(op_id, acquisition_id, ReasonRef("execution", "local_admission_busy"))
        if isinstance(out, (TransitionApplied, RecordUnlinked, TransitionNotFound)):
            return TransitionAppliedImmediate(op_id, out)
        return TransitionRejectedImmediate(
            op_id,
            acquisition_id,
            out.reason,
            detail=type(out).__name__,
        )

    def poll_completed_transitions(self) -> Sequence[CompletedTransitionEvent]:
        return ()


def _release_due_dict(project_id: ProjectId, rd: project.ReleaseDueRecord, *, acked: bool) -> dict[str, Any]:
    return {
        "project_id": project_id.value,
        "task_id": rd.attempt_id.task_id.value,
        "attempt_id": rd.attempt_id.value,
        "acquisition_id": rd.acquisition_id.value,
        "fencing_token": rd.fencing_token.value,
        "effect_id": rd.effect_id,
        "acked": acked,
    }


class _RealProjectExecutionSyncSink:
    """Exact 9-method ExecutionSyncSink backed directly by real Format-7 ``ProjectStore``."""

    def __init__(
        self,
        store: ProjectStore,
        machine_root: Path,
        project_id: ProjectId,
        agent_actor: VerifiedActor,
        publish_actor: VerifiedActor,
    ) -> None:
        self._store = store
        self._machine_root = machine_root
        self._project_id = project_id
        self._agent_actor = agent_actor
        self._publish_actor = publish_actor
        self._storage = DurableStore()
        self._results: list[ExecutionSyncResult] = []
        self._seq = 0
        self.calls: list[tuple[str, Any]] = []
        self.commit_term_actors: list[VerifiedActor] = []
        self.historical_terminal_outcomes: list[project.CommitTerminalOutcome] = []
        self.close_unconsumed_outcomes: list[project.CloseLaunchOutcome] = []
        self.compensated_closed_before_close_verified: list[AttemptId] = []
        self.ack_release_outcomes: list[project.AckReleaseOutcome] = []

    def _next_req_id(self) -> RequestId:
        self._seq += 1
        return RequestId(f"real-sync-{self._seq}")

    def _enqueue_result(
        self,
        kind: str,
        req: Any,
        *,
        authority_status: AuthorityStatus = AuthorityStatus.CURRENT,
        effect_status: EffectStatus = EffectStatus.COMMITTED,
        payload: Mapping[str, Any],
        reason: ReasonRef | None = None,
    ) -> SyncTicket:
        req_id = self._next_req_id()
        self.calls.append((kind, req))
        key = SyncOperationKey(
            kind,
            getattr(req, "acquisition_id", None),
            getattr(req, "attempt_id", None),
            decision_id=req.decision_id.value if isinstance(req, CommitTerminationSignalRequest) else None,
        )
        self._results.append(
            ExecutionSyncResult(
                request_id=req_id,
                authority_status=authority_status,
                effect_status=effect_status,
                reason=reason,
                payload=dict(payload),
            )
        )
        return SyncTicket(key=key, request_id=req_id, enqueued_at=_fmt_utc(_utc_now()))

    def _observe_payload(self, task_id: TaskId, attempt_id: AttemptId, acq_id: AcquisitionId | None) -> dict[str, Any]:
        task = self._store.reader.read_task(task_id, ensure_durable=True)
        payload: dict[str, Any] = {
            "scope_kind": "attempt",
            "verdict": kernel.ProofVerdict.VERIFIED.value,
            "project_id": self._project_id.value,
            "task_id": task_id.value,
            "attempt_id": attempt_id.value,
        }
        if acq_id is not None:
            payload["acquisition_id"] = acq_id.value
        if task is None:
            payload["task_tombstone"] = True
            return payload

        payload["task_phase"] = task.phase
        payload["terminate_running"] = task.control.terminate_running
        if task.control.terminate_running:
            payload["termination_cause"] = "cancel_terminate_running"

        # Match pending release_due for this attempt/acquisition if any.
        matched_rd: project.ReleaseDueRecord | None = None
        for rd in self._store._task_store.iter_pending_releases(task_id, ensure_durable=True):
            if rd.attempt_id == attempt_id and (acq_id is None or rd.acquisition_id == acq_id):
                matched_rd = rd
                break
        if matched_rd is not None:
            payload["release_due"] = _release_due_dict(self._project_id, matched_rd, acked=False)

        # Check active attempt.
        if task.current_attempt is not None and task.current_attempt.attempt_id == attempt_id:
            payload["attempt_status"] = task.current_attempt.phase
            payload["launch_consumed"] = task.current_attempt.launch_consumed
            if task.current_attempt.launch_claimant is not None:
                payload["winner_claimant"] = task.current_attempt.launch_claimant.to_mapping()
            return payload

        # Check detached live attempts (superseded consumed attempt).
        for det in self._store._task_store.iter_detached_live_attempts(task_id, ensure_durable=True):
            if det.attempt_id == attempt_id:
                payload["superseded"] = True
                payload["supersede_tx_id"] = det.superseded_tx_id.value
                payload["launch_consumed"] = True
                if det.settled_ref is not None:
                    payload["shared_settled"] = True
                    payload["shared_outcome"] = "historical_terminal"
                    payload["shared_proof_kind"] = "historical_terminal"
                    payload["shared_proof_ref"] = det.settled_ref
                    payload["shared_proof_digest"] = canonical_json_digest({"settled_ref": det.settled_ref})
                return payload

        # Check unconsumed close / supersede decision in task decision archive.
        for dec in reversed(list(task.tx_decisions.hot.values())):
            if dec.summary.get("attempt_id") == attempt_id.value and dec.op_kind in (
                "close_unconsumed_launch",
                "supersede_active_attempt",
                "commit_terminal",
            ):
                if dec.op_kind == "close_unconsumed_launch":
                    payload["launch_consumed"] = False
                    payload["shared_settled"] = True
                    payload["shared_outcome"] = "unconsumed_closed"
                    payload["shared_proof_kind"] = "unconsumed_closed"
                    payload["shared_proof_ref"] = dec.tx_id.value
                    payload["shared_proof_digest"] = dec.input_digest.value
                elif dec.op_kind == "supersede_active_attempt" and dec.summary.get("launch_was_unconsumed") is True:
                    payload["superseded"] = True
                    payload["supersede_tx_id"] = dec.tx_id.value
                    payload["launch_consumed"] = False
                    payload["shared_settled"] = True
                    payload["shared_outcome"] = "unconsumed_closed"
                    payload["shared_proof_kind"] = "unconsumed_closed"
                    payload["shared_proof_ref"] = dec.tx_id.value
                    payload["shared_proof_digest"] = dec.input_digest.value
                elif dec.op_kind == "commit_terminal":
                    payload["shared_settled"] = True
                    payload["shared_outcome"] = str(dec.summary.get("terminal_phase", "failed"))
                    payload["shared_proof_kind"] = "terminal_attempt"
                    payload["shared_proof_ref"] = dec.tx_id.value
                    payload["shared_proof_digest"] = dec.input_digest.value
                return payload

        # Fallback: check cold archived last_archive_ref or historical final ref.
        if task.last_archive_ref is not None and f"/{attempt_id.attempt_number}." in task.last_archive_ref.attempt_ref:
            payload["shared_settled"] = True
            payload["shared_outcome"] = task.phase
            payload["shared_proof_kind"] = "terminal_attempt"
            payload["shared_proof_ref"] = task.last_archive_ref.attempt_ref
            payload["shared_proof_digest"] = task.last_archive_ref.digest.value
            return payload

        if matched_rd is not None:
            payload["launch_consumed"] = False
        return payload

    def submit_observe_attempt(self, req: ObserveAttemptRequest) -> SyncTicket:
        payload = self._observe_payload(req.task_id, req.attempt_id, req.acquisition_id)
        return self._enqueue_result("observe_attempt", req, payload=payload)

    def submit_sync_running(self, req: SyncRunningRequest) -> SyncTicket:
        assert req.process_identity is not None
        out = self._store.sync_running_attempt(
            ProjectSyncRunningRequest(
                task_id=req.task_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                process_identity=req.process_identity,
                tx_id=TxId(f"tx-sync-{secrets.token_hex(4)}"),
            ),
            actor=self._publish_actor,
        )
        ok = out.status in ("committed", "replayed")
        payload = {
            "project_id": req.project_id.value,
            "task_id": req.task_id.value,
            "attempt_id": req.attempt_id.value,
            "acquisition_id": req.acquisition_id.value,
            "attempt_status": "running",
            "launch_consumed": True,
        }
        return self._enqueue_result(
            req.sync_kind,
            req,
            effect_status=EffectStatus.COMMITTED if ok else EffectStatus.UNKNOWN,
            payload=payload,
            reason=out.reason,
        )

    def submit_close_unconsumed_launch(self, req: CloseUnconsumedLaunchRequest) -> SyncTicket:
        aborted = read_launch_aborted(self._machine_root, req.project_id, req.attempt_id)
        assert aborted is not None and aborted.status == "COMPENSATED_CLOSED", (
            f"close_unconsumed_launch called before durable COMPENSATED_CLOSED seal "
            f"for {req.attempt_id.value}: {aborted!r}"
        )
        self.compensated_closed_before_close_verified.append(req.attempt_id)
        out = self._store.close_unconsumed_launch(
            ProjectCloseUnconsumedLaunchRequest(
                task_id=req.task_id,
                tx_id=TxId(f"tx-close-{secrets.token_hex(4)}"),
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                machine_name=_MACHINE_NAME,
                acquisition_id=req.acquisition_id,
                launch_id=req.launch_id,
                reason=req.cause,
            ),
            actor=self._agent_actor,
        )
        self.close_unconsumed_outcomes.append(out)
        base: dict[str, Any] = {
            "project_id": req.project_id.value,
            "task_id": req.task_id.value,
            "attempt_id": req.attempt_id.value,
            "acquisition_id": req.acquisition_id.value,
        }
        if out.status in ("closed_unconsumed", "replayed"):
            base["launch_consumed"] = False
            base["shared_settled"] = True
            base["shared_outcome"] = "unconsumed_closed"
            base["shared_proof_kind"] = "unconsumed_closed"
            base["shared_proof_ref"] = out.tx_id.value
            base["shared_proof_digest"] = req.aborted_digest.value
            if out.release_due is not None:
                base["release_due"] = _release_due_dict(self._project_id, out.release_due, acked=False)
            return self._enqueue_result("close_unconsumed_launch", req, payload=base, reason=out.reason)
        if out.status == "already_consumed":
            base["launch_consumed"] = True
            if out.winner_claimant is not None:
                base["winner_claimant"] = out.winner_claimant.to_mapping()
            return self._enqueue_result(
                "close_unconsumed_launch",
                req,
                effect_status=EffectStatus.NO_EFFECT,
                payload=base,
                reason=out.reason,
            )
        return self._enqueue_result(
            "close_unconsumed_launch",
            req,
            effect_status=EffectStatus.UNKNOWN,
            payload=base,
            reason=out.reason,
        )

    def submit_commit_termination_signal(self, req: CommitTerminationSignalRequest) -> SyncTicket:
        # Exercise #9 strictly with PUBLISH_EXECUTION_STATE (no local SEND_SIGNAL).
        self.commit_term_actors.append(self._publish_actor)
        dec_path = termination_decision_path(self._machine_root, req.project_id, req.attempt_id, req.decision_id.value)
        dec = read_termination_decision(dec_path, storage=self._storage)
        sig_digest = Digest(canonical_json_digest(dec.to_dict()))
        out = self._store.commit_termination_signal(
            CommitTerminationRequest(
                task_id=req.task_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                decision_id=dec.decision_id,
                signal_digest=sig_digest,
                process_identity=dec.process_identity,
                tx_id=TxId(f"tx-sig-{secrets.token_hex(4)}"),
                recorded_at=req.requested_at,
            ),
            actor=self._publish_actor,
        )
        ok = out.status in ("committed", "replayed")
        payload = {
            "project_id": req.project_id.value,
            "task_id": req.task_id.value,
            "attempt_id": req.attempt_id.value,
            "acquisition_id": req.acquisition_id.value,
            "decision_id": dec.decision_id,
        }
        return self._enqueue_result(
            "commit_termination_signal",
            req,
            effect_status=EffectStatus.COMMITTED if ok else EffectStatus.UNKNOWN,
            payload=payload,
            reason=out.reason,
        )

    def submit_commit_terminal(self, req: CommitTerminalRequest) -> SyncTicket:
        phase = "succeeded" if req.terminal_status == "succeeded" else "failed"
        reason_str = req.terminal_status or phase
        exit_rec = read_exit(self._machine_root, req.project_id, req.attempt_id)
        pi = None if exit_rec is None else exit_rec.process_identity
        sig = None if exit_rec is None else exit_rec.signal
        tx_id = TxId(f"tx-term-{secrets.token_hex(4)}")
        if req.is_historical:
            out = self._store.commit_historical_terminal(
                CommitHistoricalTerminalRequest(
                    task_id=req.task_id,
                    attempt_id=req.attempt_id,
                    fencing_token=req.fencing_token,
                    terminal_phase=phase,  # type: ignore[arg-type]
                    tx_id=tx_id,
                    completed_at=req.terminated_at,
                    exit_code=req.exit_code,
                    signal=sig,
                    reason=reason_str,
                    process_identity=pi,
                ),
                actor=self._agent_actor,
            )
            self.historical_terminal_outcomes.append(out)
            kind = "historical_terminal"
            proof_kind = "historical_terminal"
        else:
            out = self._store.commit_terminal(
                ProjectCommitTerminalRequest(
                    task_id=req.task_id,
                    attempt_id=req.attempt_id,
                    fencing_token=req.fencing_token,
                    terminal_phase=phase,  # type: ignore[arg-type]
                    tx_id=tx_id,
                    completed_at=req.terminated_at,
                    exit_code=req.exit_code,
                    signal=sig,
                    reason=reason_str,
                    process_identity=pi,
                ),
                actor=self._agent_actor,
            )
            kind = "commit_terminal"
            proof_kind = "terminal_attempt"
        ok = out.status in ("committed", "replayed")
        proof_ref = (
            out.final_archive_ref
            if out.final_archive_ref is not None
            else (out.archive_ref.attempt_ref if out.archive_ref is not None else tx_id.value)
        )
        payload: dict[str, Any] = {
            "project_id": req.project_id.value,
            "task_id": req.task_id.value,
            "attempt_id": req.attempt_id.value,
            "acquisition_id": req.acquisition_id.value,
        }
        if ok:
            payload.update(
                {
                    "shared_settled": True,
                    "shared_outcome": reason_str,
                    "shared_proof_kind": proof_kind,
                    "shared_proof_ref": proof_ref,
                    "shared_proof_digest": req.transition_digest.value,
                }
            )
        return self._enqueue_result(
            kind,
            req,
            effect_status=EffectStatus.COMMITTED if ok else EffectStatus.UNKNOWN,
            payload=payload,
            reason=out.reason,
        )

    def submit_ack_release_due(self, req: AckReleaseDueRequest) -> SyncTicket:
        out = self._store.ack_release_due(
            req.task_id,
            req.release_due_effect_id,
            actor=self._agent_actor,
            tx_id=TxId(f"tx-ack-{secrets.token_hex(4)}"),
        )
        self.ack_release_outcomes.append(out)
        ok = out.status in ("acked", "already_acked")
        payload = {
            "project_id": req.project_id.value,
            "task_id": req.task_id.value,
            "attempt_id": req.attempt_id.value,
            "acquisition_id": req.acquisition_id.value,
            "release_due": {
                "project_id": req.project_id.value,
                "task_id": req.task_id.value,
                "attempt_id": req.attempt_id.value,
                "acquisition_id": req.acquisition_id.value,
                "fencing_token": req.fencing_token.value,
                "effect_id": req.release_due_effect_id,
                "acked": True,
            },
        }
        return self._enqueue_result(
            "ack_release_due",
            req,
            effect_status=EffectStatus.COMMITTED if ok else EffectStatus.UNKNOWN,
            payload=payload,
            reason=out.reason,
        )

    def submit_reconcile_tx(self, req: ReconcileTxRequest) -> SyncTicket:
        return self._enqueue_result(
            "reconcile_tx",
            req,
            effect_status=EffectStatus.UNKNOWN,
            payload={"project_id": req.project_id.value, "task_id": req.task_id.value},
        )

    def poll_results(self, *, max_items: int = 64) -> Sequence[ExecutionSyncResult]:
        out = self._results[:max_items]
        del self._results[:max_items]
        return tuple(out)

    def inflight_keys(self) -> frozenset[SyncOperationKey]:
        return frozenset()


# ---------------------------------------------------------------------------
# Full real harness: ProjectStore + CapacityLedger + AttemptSupervisor
# ---------------------------------------------------------------------------


@dataclass
class _AuthorizedAttempt:
    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    acquisition_id: AcquisitionId
    launch_id: LaunchId
    seed: RunnerClaimantSeed
    gpu_ids: tuple[int, ...]


class _LaunchHarness:
    def __init__(self, root: Path, *, handoff_timeout_s: float = 30.0) -> None:
        self.root = root
        self.shared_root = root / "shared"
        self.machine_root = root / "machine"
        self.ctrl_dir = root / "ctrl"
        self.logs_dir = root / "logs"
        self.ctrl_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.host_id, self.boot_id, self.pid_ns, _, _ = current_process_identity_parts()
        self.durable = DurableStore()
        self.sink = _RecordingSink()
        self.store = ProjectStore(
            self.shared_root,
            storage=self.durable,
            projection_sink=self.sink,
            require_class_a_for_multiwriter=False,
        )
        self.cli_actor = VerifiedActor(
            principal=PrincipalKind.CLI,
            machine_name=_MACHINE_NAME,
            capabilities=_CLI_CAPS,
        )
        self.runner_actor = VerifiedActor(
            principal=PrincipalKind.RUNNER,
            machine_name=_MACHINE_NAME,
            capabilities=_RUNNER_CAPS,
        )
        self.identity = self.store.initialize_project(actor=self.cli_actor, updated_at=_utc_now())
        self.project_id = self.identity.project_id

        self.machine_paths = MachinePaths(self.machine_root, allow_volatile_for_test=True)
        replaced = IdentityReplacementStore(self.machine_paths).replace_identity(
            machine_name=_MACHINE_NAME,
            agent_mode="daemon",
            loop_interval_s=2.0,
            seed=_SEED_HEX,
            transaction_id=OperationId(f"init-{secrets.token_hex(4)}"),
        )
        self.runtime_id = replaced.new_runtime_id
        self.reg_gen = Incarnation(secrets.token_hex(16))

        self.agent_actor = VerifiedActor(
            principal=PrincipalKind.LIVE_AGENT,
            machine_name=_MACHINE_NAME,
            capabilities=_LIVE_CAPS,
            runtime_id=self.runtime_id,
            executor_epoch=_EPOCH,
            registration_generation=self.reg_gen,
        )
        self.publish_actor = VerifiedActor(
            principal=PrincipalKind.LIVE_AGENT,
            machine_name=_MACHINE_NAME,
            capabilities=_PUBLISH_ONLY_CAPS,
            runtime_id=self.runtime_id,
            executor_epoch=_EPOCH,
            registration_generation=self.reg_gen,
        )
        self.store.register_machine(
            RegisterMachineRequest(
                machine_name=_MACHINE_NAME,
                runtime_id=self.runtime_id,
                shared_root=self.shared_root,
                host_id=self.host_id,
                registration_generation=self.reg_gen,
                now_utc=_utc_now(),
            ),
            actor=self.agent_actor,
        )
        cfg_store = MachineConfigStore(self.machine_paths)
        cfg_store.set_idle_job_config(
            enabled=False,
            command="python -c pass",
            gpu_ids=(3,),
            idle_delay_seconds=60,
            stop_timeout_seconds=10,
        )
        gpu_policy: dict[str, object] = {
            "schema_version": 2,
            "revision": 1,
            "usable_gpu_ids": [0, 1, 2, 3],
            "draining_gpu_ids": [],
        }
        atomic_replace_json(self.machine_paths.gpu_policy_file, gpu_policy, max_bytes=65_536, mode=0o644)

        self.ledger = CapacityLedger(self.machine_paths, runtime_id=self.runtime_id, runtime_generation=1)
        assert not isinstance(self.ledger.set_cpu_lane_capacity(4, blocking=True), BusyLockYield)
        slot_res = self.ledger.initialize_preemptible_lease_slot(capabilities=_LIVE_CAPS, blocking=True)
        assert not isinstance(slot_res, BusyLockYield)
        census = self.ledger.run_cold_start_census(blocking=True)
        assert not isinstance(census, BusyLockYield) and census.census_complete

        self.resp_sink = _RealResponsibilitySink(self.ledger)
        self.sync_sink = _RealProjectExecutionSyncSink(
            self.store,
            self.machine_root,
            self.project_id,
            self.agent_actor,
            self.publish_actor,
        )
        self.handoff_timeout_s = handoff_timeout_s
        self.now_override: str | None = None
        self.mono_offset_s: float = 0.0
        self.supervisor = self.make_supervisor()
        self.procs: list[subprocess.Popen[Any]] = []
        self.pgids: list[int] = []

    def make_supervisor(self) -> AttemptSupervisor:
        sup = AttemptSupervisor(
            machine_root=self.machine_root,
            instance_id=_INSTANCE_ID,
            capabilities=_LIVE_CAPS,
            responsibilities=self.resp_sink,
            sync_sink=self.sync_sink,
            locks=LockHierarchy(),
            storage=self.durable,
            launch_handoff_timeout_seconds=self.handoff_timeout_s,
            live_observation_ttl_seconds=0.0,
            now_utc_fn=(lambda: self.now_override if self.now_override is not None else _fmt_utc(_utc_now())),
            monotonic_fn=(lambda: time.monotonic() + self.mono_offset_s),
        )
        st = sup.cold_start_census(_make_budget())
        assert st.census_complete
        return sup

    def submit_task(
        self,
        task_id: TaskId,
        *,
        command: tuple[str, ...],
        gpu_ids: tuple[int, ...] = (0,),
        env: dict[str, str] | None = None,
    ) -> None:
        now = _utc_now()
        req = SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=command,
                    working_directory=str(self.root),
                    lane=kernel.Lane.GPU if gpu_ids else kernel.Lane.CPU,
                    requested_gpus=len(gpu_ids),
                    requested_cpus=None if gpu_ids else 1,
                    name=f"p0b-{task_id.value}",
                    task_id=task_id,
                    env=env,
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_NAME,)),
                ),
            ),
            target_group=None,
            create_group=False,
            idempotency_key=f"idem-{secrets.token_hex(6)}",
        )
        prep = self.store.prepare_submission(req, actor=self.cli_actor, updated_at=now)
        self.store.continue_submission(
            prep.operation_id,
            ExpectedRevision(prep.prepared_rev),
            actor=self.cli_actor,
            updated_at=now + timedelta(milliseconds=10),
        )

    def reserve_and_authorize(self, task_id: TaskId, *, gpu_ids: tuple[int, ...] = (0,)) -> _AuthorizedAttempt:
        now = _utc_now()
        acq_id = AcquisitionId(f"acq-{secrets.token_hex(6)}")
        launch_id = LaunchId(secrets.token_hex(16))
        claim_tx = TxId(f"tx-claim-{secrets.token_hex(4)}")
        auth_tx = TxId(f"tx-auth-{secrets.token_hex(4)}")

        res = self.ledger.reserve_provisional(
            ProvisionalReserveRequest(
                project_id=self.project_id,
                shared_root=self.shared_root,
                machine_name=_MACHINE_NAME,
                binding_generation=self.reg_gen,
                task_id=task_id,
                group_name=None,
                lane="gpu" if gpu_ids else "cpu",
                gpu_ids=gpu_ids if gpu_ids else None,
                cpu_slots=None if gpu_ids else 1,
                admission_role="primary",
                admitted_as_borrow=False,
                gpu_limit_gpus=4 if gpu_ids else None,
                group_worker_set_epoch=None,
                worker_state_epoch=None,
                expected_registry_revision=Revision(1),
                acquisition_id=acq_id,
            ),
            capabilities=_LIVE_CAPS,
            blocking=True,
        )
        assert isinstance(res, ReservedProvisional), res
        gate = self.ledger.commit_send_gate(
            acq_id,
            ExpectedRevision(Revision(res.record.rev)),
            capabilities=_LIVE_CAPS,
            tx_id=claim_tx,
            epoch=_EPOCH,
            request_id=RequestId(f"req-claim-{secrets.token_hex(4)}"),
            blocking=True,
        )
        assert isinstance(gate, SendGateCommitted), gate

        claim_out = self.store.commit_claim(
            CommitClaimRequest(
                task_id=task_id,
                tx_id=claim_tx,
                machine_name=_MACHINE_NAME,
                acquisition_id=acq_id,
                assigned_gpus=gpu_ids,
                authority_mode=AuthorityMode.BOUNDED_LEASE,
                clock_observation=_clock_obs(now, self.boot_id),
                lease_ttl_seconds=120.0,
                updated_at=now,
            ),
            actor=self.agent_actor,
        )
        assert claim_out.status == "committed" and claim_out.active_claim is not None
        att_id = claim_out.active_claim.attempt_id
        tok = claim_out.active_claim.fencing_token

        tr1 = self.ledger.apply_transition(
            acq_id,
            ExpectedRevision(Revision(gate.record.rev)),
            MarkClaimCommitted(att_id, att_id.attempt_number, tok, claim_tx),
            capabilities=_LIVE_CAPS,
            blocking=True,
        )
        assert isinstance(tr1, TransitionApplied), tr1

        auth_out = self.store.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=task_id,
                tx_id=auth_tx,
                attempt_id=att_id,
                fencing_token=tok,
                machine_name=_MACHINE_NAME,
                acquisition_id=acq_id,
                launch_id=launch_id,
                caller_clock=_clock_obs(now, self.boot_id),
                updated_at=now + timedelta(milliseconds=10),
            ),
            actor=self.agent_actor,
        )
        assert auth_out.status == "authorized", auth_out.reason

        tr2 = self.ledger.apply_transition(
            acq_id,
            ExpectedRevision(Revision(tr1.record.rev)),
            MarkLaunchAuthorized(launch_id, False),
            capabilities=_LIVE_CAPS,
            blocking=True,
        )
        assert isinstance(tr2, TransitionApplied), tr2

        seed = RunnerClaimantSeed(
            runtime_id=self.runtime_id,
            project_id=self.project_id,
            binding_gen=self.reg_gen,
            acquisition_id=acq_id,
            task_id=task_id,
            attempt_id=att_id,
            attempt_number=att_id.attempt_number,
            fencing_token=tok,
            launch_id=launch_id,
        )
        return _AuthorizedAttempt(task_id, att_id, tok, acq_id, launch_id, seed, gpu_ids)

    def spawn_runner(
        self,
        auth: _AuthorizedAttempt,
        *,
        runner_nonce: Nonce | None = None,
        mode: str = "real",
        runner_tag: str = "r1",
        tamper_task_env: bool = False,
        use_default_guardian: bool = False,
    ) -> subprocess.Popen[str]:
        nonce = Nonce(secrets.token_hex(16)) if runner_nonce is None else runner_nonce
        proc = _spawn_real_runner_subprocess(
            src_root=SRC_ROOT,
            shared_root=self.shared_root,
            machine_root=self.machine_root,
            seed=auth.seed,
            runner_nonce=nonce,
            shared_log_path=self.logs_dir / f"{auth.attempt_id.value}.log",
            working_directory=self.root,
            runtime_id=self.runtime_id,
            registration_generation=self.reg_gen,
            mode=mode,
            control_dir=self.ctrl_dir,
            runner_tag=runner_tag,
            tamper_task_env=tamper_task_env,
            use_default_guardian=use_default_guardian,
        )
        self.procs.append(proc)
        return proc

    def tick(self, rounds: int = 1) -> None:
        for _ in range(rounds):
            self.supervisor.step_local_safety_path(_make_budget())
            self.supervisor.step_sync_and_reconcile(_make_budget())

    def record(self, acq_id: AcquisitionId) -> LocalResponsibilityRecord | None:
        return self.ledger.get_responsibility(acq_id)

    def held_gpus(self) -> set[int]:
        snap = self.ledger.observe_readonly()
        return set(snap.held_gpu_ids)

    def attach_consumed_attempt(self, task_id: TaskId, attempt_number: int, *, offset_s: int) -> None:
        """Attach a consumed starting attempt N >= 2 for fast 105x supersede pagination tests."""
        tasks = self.store._task_store
        tx_engine = self.store._services().project_tx
        head = self.store.reader.read_task(task_id, ensure_durable=True)
        assert head is not None and head.rev is not None
        token = max(head.fencing_epoch, attempt_number) + 1
        aid = AttemptId(task_id, attempt_number)
        launch_id = LaunchId(f"lch-{attempt_number:04d}")
        acq_id = AcquisitionId(f"acq-{attempt_number:04d}")
        ts_str = _fmt_utc_sec(datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=offset_s))
        claim = TaskActiveClaim(
            attempt_id=aid,
            attempt_number=attempt_number,
            fencing_token=FencingToken(token),
            machine_name=_MACHINE_NAME,
            runtime_id=self.runtime_id,
            registration_generation=self.reg_gen,
            acquisition_id=acq_id,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=AuthorityMode.HOLDER_BOUND,
        )
        claimant = LaunchClaimant(
            runtime_id=self.runtime_id,
            project_id=self.project_id,
            binding_gen=self.reg_gen,
            acquisition_id=acq_id,
            attempt_id=aid,
            fencing_token=FencingToken(token),
            launch_id=launch_id,
            runner_nonce=Nonce(f"{attempt_number:032x}"),
            host_id=self.host_id,
            boot_id=self.boot_id,
            pid_ns=self.pid_ns,
            wrapper_pid=20000 + attempt_number,
            wrapper_start_ticks=30000 + attempt_number,
        )
        attempt = TaskCurrentAttempt(
            attempt_id=aid,
            attempt_number=attempt_number,
            phase="starting",
            launch_id=launch_id,
            launch_authorized_at=ts_str,
            launch_handoff_timeout_seconds=30.0,
            launch_consumed=True,
            launch_claimant=claimant,
            timestamps={"claimed_at": ts_str},
        )
        claim_tx = TxId(f"claim-{attempt_number:04d}")
        nonce = f"{attempt_number + 10000:032x}"
        decision = TxDecisionRecord(
            tx_id=claim_tx,
            subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
            op_kind="commit_claim",
            outcome="committed",
            commit_nonce=nonce,
            input_digest=Digest(canonical_json_digest({"tx": claim_tx.value})),
            rev=head.rev.value + 1,
            summary={"attempt_id": aid.value, "fencing_token": token},
        )
        next_agg, pre_commit = tasks.prepare_overflows(
            head,
            tx_id=claim_tx,
            add_decisions=(decision,),
            updated_at=ts_str,
            phase="running",
            phase_changed_at=ts_str,
            fencing_epoch=token,
            next_attempt_number=attempt_number + 1,
            active_claim=claim,
            current_attempt=attempt,
        )
        res = tasks.publish_task_via_tx(
            tx_engine,
            task_id,
            expected_rev=ExpectedRevision(head.rev),
            tx_id=claim_tx,
            commit_nonce=nonce,
            build_update=lambda _cur: (next_agg, pre_commit, ()),
            actor=self.agent_actor,
            updated_at=ts_str,
        )
        assert res.outcome == "won"

    def cleanup(self) -> None:
        for pgid in self.pgids:
            _kill_pgid_if_alive(pgid)
        for proc in self.procs:
            _kill_and_reap(proc)


def _new_task_id(seed: int) -> TaskId:
    return TaskId(f"p0b{seed:09d}")


def _new_harness(root: Path, *, handoff_timeout_s: float = 30.0) -> _LaunchHarness:
    return _LaunchHarness(root, handoff_timeout_s=handoff_timeout_s)


def _transition_names(sink: _RealResponsibilitySink, acq_id: AcquisitionId) -> list[str]:
    return [type(tr).__name__ for a, tr, _c in sink.transitions if a == acq_id]


# ---------------------------------------------------------------------------
# P0-B-1: Pending-Only full path (SIGSTOP -> ALIVE/hold, SIGKILL -> close, race)
# ---------------------------------------------------------------------------


def test_p0_b1_pending_only_sigstop_preserves_capacity_then_sigkill_closes_unconsumed(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        tid = _new_task_id(101)
        h.submit_task(tid, command=(sys.executable, "-c", "print('must-not-run')"), gpu_ids=(0,))
        auth = h.reserve_and_authorize(tid, gpu_ids=(0,))
        nonce1 = Nonce(secrets.token_hex(16))

        runner1 = h.spawn_runner(auth, runner_nonce=nonce1, mode="wait_after_pending", runner_tag="r1")
        _wait_until(lambda: (h.ctrl_dir / "after_pending_r1.json").is_file(), msg="runner1 did not reach after_pending")
        pending = read_intent_pending(h.machine_root, h.project_id, auth.attempt_id)
        assert pending is not None and pending.claimant.runner_nonce == nonce1

        # Inject real SIGSTOP on runner1 before ConsumeLaunch and hold for >= 3.0s wall-clock.
        os.kill(runner1.pid, signal.SIGSTOP)
        _wait_until(lambda: _read_proc_state_char(runner1.pid) in ("T", "t"), msg="runner1 did not enter SIGSTOP")

        # Supervisor MUST see ALIVE, bind claimant, preserve capacity, NEVER seal or close across the full 3.0s.
        stop_started = time.monotonic()
        stop_deadline = stop_started + 3.0
        suspend_ticks = 0
        while True:
            h.tick(1)
            suspend_ticks += 1
            assert _read_proc_state_char(runner1.pid) in ("T", "t")
            rec = h.record(auth.acquisition_id)
            assert rec is not None
            assert rec.state is _S.LAUNCH_INTENT
            assert rec.capacity_held is True
            assert 0 in h.held_gpus()
            assert read_launch_aborted(h.machine_root, h.project_id, auth.attempt_id) is None
            assert h.sync_sink.close_unconsumed_outcomes == []
            if time.monotonic() >= stop_deadline:
                break
            time.sleep(0.25)
        assert time.monotonic() - stop_started >= 3.0
        assert suspend_ticks >= 4

        # SIGCONT keeps runner alive; still holding capacity.
        os.kill(runner1.pid, signal.SIGCONT)
        _wait_until(lambda: _read_proc_state_char(runner1.pid) not in ("T", "t"), msg="runner1 did not resume")
        h.tick(2)
        rec_resumed = h.record(auth.acquisition_id)
        assert rec_resumed is not None and rec_resumed.capacity_held is True
        assert read_launch_aborted(h.machine_root, h.project_id, auth.attempt_id) is None

        # Now SIGKILL runner1 BEFORE ConsumeLaunch.
        os.kill(runner1.pid, signal.SIGKILL)
        runner1.wait(timeout=5.0)

        # Supervisor seals COMPENSATED_CLOSED under LAUNCH_GATE(50, NB), calls #10 close_unconsumed_launch,
        # and releases GPU 0 via MarkUnstartedClosed.
        _wait_until(
            lambda: (h.tick(1) or True) and h.record(auth.acquisition_id) is None,
            timeout_s=10.0,
            msg="Pending-Only SIGKILL did not settle and retire",
        )
        assert 0 not in h.held_gpus()
        assert auth.attempt_id in h.sync_sink.compensated_closed_before_close_verified
        assert any(o.status == "closed_unconsumed" for o in h.sync_sink.close_unconsumed_outcomes)
        names = _transition_names(h.resp_sink, auth.acquisition_id)
        assert "MarkLaunchPending" in names
        assert "MarkUnstartedClosed" in names
        assert "IssueCleanupReceipt" in names
        assert "RetireResponsibility" in names

        # Seal must also block a delayed second runner re-entering the same (attempt_id, launch_id)
        # before evidence is retired; re-verify with a fresh unretired attempt right after sealing.
        tid2 = _new_task_id(102)
        h.submit_task(tid2, command=(sys.executable, "-c", "raise SystemExit(99)"), gpu_ids=(0,))
        auth2 = h.reserve_and_authorize(tid2, gpu_ids=(0,))
        r_dead = h.spawn_runner(auth2, mode="wait_after_pending", runner_tag="dead2")
        _wait_until(lambda: (h.ctrl_dir / "after_pending_dead2.json").is_file(), msg="dead2 pending missing")
        os.kill(r_dead.pid, signal.SIGKILL)
        r_dead.wait(timeout=5.0)
        # Tick until launch_aborted.json is durably written (before evidence cleanup removes it).
        for _ in range(3):
            h.tick(1)
            ab2 = read_launch_aborted(h.machine_root, h.project_id, auth2.attempt_id)
            if ab2 is not None:
                break
        ab2 = read_launch_aborted(h.machine_root, h.project_id, auth2.attempt_id)
        assert ab2 is not None and ab2.status == "COMPENSATED_CLOSED"

        delayed = h.spawn_runner(auth2, mode="real", runner_tag="delayed2")
        delayed.wait(timeout=10.0)
        out2 = _read_json_strict(h.ctrl_dir / "outcome_delayed2.json")
        assert out2["status"] == "launch_aborted"
        assert out2["exit_code"] == 0
        assert out2["registration_written"] is False
        assert out2["exit_written"] is False
        assert read_launch_intent(h.machine_root, h.project_id, auth2.attempt_id) is None
        assert read_registration(h.machine_root, h.project_id, auth2.attempt_id) is None
        assert read_exit(h.machine_root, h.project_id, auth2.attempt_id) is None
        assert_lock_stack_empty()
    finally:
        h.cleanup()


def test_p0_b1_pending_only_raced_with_won_consume_transitions_to_consumed_only(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        tid = _new_task_id(103)
        h.submit_task(tid, command=(sys.executable, "-c", "print('must-not-run')"), gpu_ids=(1,))
        auth = h.reserve_and_authorize(tid, gpu_ids=(1,))

        runner = h.spawn_runner(auth, mode="wait_after_pending", runner_tag="race_win")
        _wait_until(
            lambda: (h.ctrl_dir / "after_pending_race_win.json").is_file(),
            msg="runner did not write intent_pending.json",
        )
        pending = read_intent_pending(h.machine_root, h.project_id, auth.attempt_id)
        assert pending is not None

        # Inject: old ConsumeLaunch already won in shared store BEFORE SIGKILL.
        won = h.store.consume_launch(pending.claimant, actor=h.runner_actor)
        assert won.status is ConsumeLaunchStatus.FIRST_GRANTED

        os.kill(runner.pid, signal.SIGKILL)
        runner.wait(timeout=5.0)

        # Supervisor must seamlessly convert Pending-Only -> Consumed-Only (P0-B-2):
        # seal COMPENSATED_CLOSED, release GPU via MarkUnstartedClosed(shared_settled=False),
        # and settle shared terminal with launch_consumed_creator_dead_before_intent.
        seen_aborted: LaunchAbortedRecord | None = None
        for _ in range(16):
            h.tick(1)
            ab = read_launch_aborted(h.machine_root, h.project_id, auth.attempt_id)
            if ab is not None:
                seen_aborted = ab
            if h.record(auth.acquisition_id) is None:
                break

        assert h.record(auth.acquisition_id) is None
        assert 1 not in h.held_gpus()
        assert seen_aborted is not None and seen_aborted.status == "COMPENSATED_CLOSED"
        assert read_launch_intent(h.machine_root, h.project_id, auth.attempt_id) is None
        assert read_registration(h.machine_root, h.project_id, auth.attempt_id) is None
        assert read_exit(h.machine_root, h.project_id, auth.attempt_id) is None

        task_after = h.store.reader.read_task(tid, ensure_durable=True)
        assert task_after is not None and task_after.phase == "failed"
        assert task_after.phase_reason == "launch_consumed_creator_dead_before_intent"
        assert any(
            isinstance(req, CommitTerminalRequest)
            and req.terminal_status == "launch_consumed_creator_dead_before_intent"
            for _k, req in h.sync_sink.calls
        )
        names = _transition_names(h.resp_sink, auth.acquisition_id)
        assert "MarkUnstartedClosed" in names
        assert "MarkSharedSettled" in names
        assert_lock_stack_empty()
    finally:
        h.cleanup()


# ---------------------------------------------------------------------------
# P0-B-2: Consumed-Only full path (UNKNOWN reply, SIGKILL pre-intent, chmod 000)
# ---------------------------------------------------------------------------


def test_p0_b2_consumed_only_unknown_reply_and_sigkill_before_intent(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        # (a) Simulated lost reply (ConsumeLaunchStatus.UNKNOWN) after real shared flip.
        tid_a = _new_task_id(201)
        h.submit_task(tid_a, command=(sys.executable, "-c", "raise SystemExit(77)"), gpu_ids=(0,))
        auth_a = h.reserve_and_authorize(tid_a, gpu_ids=(0,))
        runner_a = h.spawn_runner(auth_a, mode="real_then_lost_reply", runner_tag="lost_a")
        runner_a.wait(timeout=10.0)

        out_a = _read_json_strict(h.ctrl_dir / "outcome_lost_a.json")
        assert out_a["status"] == "unknown_consume"
        assert out_a["exit_code"] == 1
        assert out_a["registration_written"] is False
        assert out_a["exit_written"] is False
        assert read_launch_intent(h.machine_root, h.project_id, auth_a.attempt_id) is None
        assert read_registration(h.machine_root, h.project_id, auth_a.attempt_id) is None
        assert read_exit(h.machine_root, h.project_id, auth_a.attempt_id) is None
        task_a_mid = h.store.reader.read_task(tid_a, ensure_durable=True)
        assert task_a_mid is not None and task_a_mid.current_attempt is not None
        assert task_a_mid.current_attempt.launch_consumed is True

        # Supervisor recovers lost-reply Consumed-Only attempt cleanly.
        for _ in range(16):
            h.tick(1)
            if h.record(auth_a.acquisition_id) is None:
                break
        assert h.record(auth_a.acquisition_id) is None
        assert 0 not in h.held_gpus()
        task_a_end = h.store.reader.read_task(tid_a, ensure_durable=True)
        assert task_a_end is not None and task_a_end.phase == "failed"
        assert task_a_end.phase_reason == "launch_consumed_creator_dead_before_intent"

        # (b) FIRST_GRANTED received, then SIGKILL before create_if_absent_json(intent.json).
        tid_b = _new_task_id(202)
        h.submit_task(tid_b, command=(sys.executable, "-c", "raise SystemExit(77)"), gpu_ids=(2,))
        auth_b = h.reserve_and_authorize(tid_b, gpu_ids=(2,))
        runner_b = h.spawn_runner(auth_b, mode="real_then_hold_before_intent", runner_tag="kill_b")
        _wait_until(
            lambda: (h.ctrl_dir / "after_consume_kill_b.json").is_file(),
            msg="runner_b did not receive FIRST_GRANTED",
        )
        c_info = _read_json_strict(h.ctrl_dir / "after_consume_kill_b.json")
        assert c_info["status"] == ConsumeLaunchStatus.FIRST_GRANTED.value

        # While alive (and SIGSTOPped), GPU 2 MUST stay held.
        os.kill(runner_b.pid, signal.SIGSTOP)
        _wait_until(lambda: _read_proc_state_char(runner_b.pid) in ("T", "t"), msg="runner_b not stopped")
        h.tick(3)
        rec_b_alive = h.record(auth_b.acquisition_id)
        assert rec_b_alive is not None and rec_b_alive.capacity_held is True
        assert 2 in h.held_gpus()
        assert read_launch_aborted(h.machine_root, h.project_id, auth_b.attempt_id) is None

        # SIGKILL runner_b before intent.json; healthy local FS proves intent/reg/exit ENOENT.
        os.kill(runner_b.pid, signal.SIGKILL)
        runner_b.wait(timeout=5.0)

        ab_b_seen: LaunchAbortedRecord | None = None
        for _ in range(16):
            h.tick(1)
            ab = read_launch_aborted(h.machine_root, h.project_id, auth_b.attempt_id)
            if ab is not None:
                ab_b_seen = ab
            if h.record(auth_b.acquisition_id) is None:
                break
        assert h.record(auth_b.acquisition_id) is None
        assert 2 not in h.held_gpus()
        assert ab_b_seen is not None and ab_b_seen.status == "COMPENSATED_CLOSED"
        assert read_launch_intent(h.machine_root, h.project_id, auth_b.attempt_id) is None
        assert read_registration(h.machine_root, h.project_id, auth_b.attempt_id) is None
        assert read_exit(h.machine_root, h.project_id, auth_b.attempt_id) is None

        task_b_end = h.store.reader.read_task(tid_b, ensure_durable=True)
        assert task_b_end is not None and task_b_end.phase == "failed"
        assert task_b_end.phase_reason == "launch_consumed_creator_dead_before_intent"
        assert "MarkUnstartedClosed" in _transition_names(h.resp_sink, auth_b.acquisition_id)
        assert_lock_stack_empty()
    finally:
        h.cleanup()


def _chmod_tree_for_unprivileged(root: Path, dir_mode: int, file_mode: int) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, dir_mode)
        for fname in filenames:
            os.chmod(Path(dirpath) / fname, file_mode)
        for dname in dirnames:
            os.chmod(Path(dirpath) / dname, dir_mode)


def _run_supervisor_tick_as_nobody(h: _LaunchHarness, acq_id: AcquisitionId) -> tuple[str, bool, bool, int]:
    """Run ``AttemptSupervisor`` in a fresh ``python -I`` subprocess dropping euid to ``nobody``.

    Imports ``qexp_v2`` modules before dropping privileges (since source files may be ``0600``),
    then drops ``egid``/``euid`` to ``nobody`` so ``chmod 000`` hits genuine kernel ``EACCES``
    without invoking ``os.fork()`` in a multi-threaded pytest process.
    """
    probe_code = r"""
import os, pwd, sys, time
from datetime import datetime, timezone
from pathlib import Path

src_root, machine_root_s, runtime_id_s, acq_id_s = sys.argv[1:5]
sys.path.insert(0, src_root)

from qqtools.plugins.qexp.execution import AttemptSupervisor
from qqtools.plugins.qexp.execution.ports import (
    ExecutionSyncResult,
    SyncOperationKey,
    SyncTicket,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    InstanceId,
    PrincipalKind,
    ReasonRef,
    RequestId,
    RuntimeId,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    BusyLockYield,
    CapacityLedger,
    MachinePaths,
    RecordUnlinked,
    TransitionApplied,
    TransitionNotFound,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_bytes
from qqtools.plugins.qexp.storage.locks import LockHierarchy
from qqtools.plugins.qexp.storage.store import DurableStore

class _Resp:
    def __init__(self, ledger):
        self._ledger = ledger
    def read_census(self, *, max_records=4096, blocking=False):
        return self._ledger.read_census(max_records=max_records, blocking=blocking)
    def iter_responsibilities(self):
        return self._ledger.list_responsibilities(blocking=False)
    def read_responsibility(self, acquisition_id):
        return self._ledger.get_responsibility(acquisition_id)
    def submit_transition(self, acquisition_id, expected_rev, transition, *, capabilities, op_id, request_id=None):
        out = self._ledger.apply_transition(
            acquisition_id, expected_rev, transition, capabilities=capabilities, blocking=False
        )
        if isinstance(out, BusyLockYield):
            return TransitionRejectedImmediate(op_id, acquisition_id, ReasonRef("execution", "local_admission_busy"))
        if isinstance(out, (TransitionApplied, RecordUnlinked, TransitionNotFound)):
            return TransitionAppliedImmediate(op_id, out)
        return TransitionRejectedImmediate(op_id, acquisition_id, out.reason, detail=type(out).__name__)
    def poll_completed_transitions(self):
        return ()

class _Sync:
    def __init__(self):
        self.close_calls = 0
        self._seq = 0
    def _ticket(self, kind, req):
        self._seq += 1
        key = SyncOperationKey(kind, getattr(req, "acquisition_id", None), getattr(req, "attempt_id", None))
        return SyncTicket(key=key, request_id=RequestId(f"nb-{self._seq}"), enqueued_at="2026-12-22T00:00:00.000000Z")
    def submit_sync_running(self, req):
        return self._ticket(req.sync_kind, req)
    def submit_close_unconsumed_launch(self, req):
        self.close_calls += 1
        return self._ticket("close_unconsumed_launch", req)
    def submit_commit_termination_signal(self, req):
        return self._ticket("commit_termination_signal", req)
    def submit_commit_terminal(self, req):
        self.close_calls += 1
        return self._ticket("commit_terminal", req)
    def submit_observe_attempt(self, req):
        return self._ticket("observe_attempt", req)
    def submit_ack_release_due(self, req):
        return self._ticket("ack_release_due", req)
    def submit_reconcile_tx(self, req):
        return self._ticket("reconcile_tx", req)
    def poll_results(self, *, max_items=64):
        return ()
    def inflight_keys(self):
        return frozenset()

nb = pwd.getpwnam("nobody")
os.setegid(nb.pw_gid)
os.seteuid(nb.pw_uid)
try:
    machine_root = Path(machine_root_s)
    paths = MachinePaths(machine_root, allow_volatile_for_test=True)
    ledger = CapacityLedger(paths, runtime_id=RuntimeId(runtime_id_s), runtime_generation=1)
    sync_sink = _Sync()
    sup = AttemptSupervisor(
        machine_root=machine_root,
        instance_id=InstanceId("1" * 32),
        capabilities=effective_capabilities(PrincipalKind.LIVE_AGENT),
        responsibilities=_Resp(ledger),
        sync_sink=sync_sink,
        locks=LockHierarchy(),
        storage=DurableStore(),
        launch_handoff_timeout_seconds=30.0,
        live_observation_ttl_seconds=0.0,
        now_utc_fn=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
    )
    def _budget():
        pol = WorkBudgetPolicy(items_limit=64, operations_limit=512, soft_deadline_ms=10_000, initial_batch_size=4)
        return WorkBudget(pol, clock_ns=time.monotonic_ns)
    census = ledger.run_cold_start_census(blocking=True)
    assert not isinstance(census, BusyLockYield) and census.census_complete, repr(census)
    st = sup.cold_start_census(_budget())
    assert st.census_complete, repr(st)
    for _ in range(3):
        sup.step_local_safety_path(_budget())
        sup.step_sync_and_reconcile(_budget())
    rec = ledger.get_responsibility(AcquisitionId(acq_id_s))
    assert rec is not None
    payload = {
        "state": rec.state.value,
        "capacity_held": rec.capacity_held,
        "gpu_held": (0 in set(ledger.observe_readonly().held_gpu_ids)),
        "close_calls": sync_sink.close_calls,
    }
    sys.stdout.write(canonical_json_bytes(payload, record_type="nobody_res").decode("utf-8"))
finally:
    os.seteuid(0)
    os.setegid(0)
"""
    res = subprocess.run(
        [sys.executable, "-I", "-c", probe_code, str(SRC_ROOT), str(h.machine_root), h.runtime_id.value, acq_id.value],
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"unprivileged supervisor subprocess failed (rc={res.returncode}): "
            f"stdout={res.stdout!r} stderr={res.stderr!r}"
        )
    data = storage.StrictJsonCodec(max_depth=8).decode_bytes(
        res.stdout.encode("utf-8"), max_bytes=4096, record_type="nobody_res"
    )
    return str(data["state"]), bool(data["capacity_held"]), bool(data["gpu_held"]), int(data["close_calls"])


def test_p0_b2_consumed_only_unreadable_chmod_000_fails_closed_then_recovers() -> None:
    with tempfile.TemporaryDirectory(prefix="qexp-p0b2-eacces-", dir="/tmp") as td:
        root = Path(td)
        os.chmod(root, 0o755)
        h = _new_harness(root)
        ev_dir: Path | None = None
        try:
            tid = _new_task_id(203)
            h.submit_task(tid, command=(sys.executable, "-c", "raise SystemExit(77)"), gpu_ids=(0,))
            auth = h.reserve_and_authorize(tid, gpu_ids=(0,))
            runner = h.spawn_runner(auth, mode="real_then_hold_before_intent", runner_tag="eacces")
            _wait_until(
                lambda: (h.ctrl_dir / "after_consume_eacces.json").is_file(),
                msg="runner did not receive FIRST_GRANTED",
            )
            os.kill(runner.pid, signal.SIGKILL)
            runner.wait(timeout=5.0)
            # Advance AUTH_PENDING -> LAUNCH_INTENT while readable.
            h.tick(1)
            rec_pre = h.record(auth.acquisition_id)
            assert rec_pre is not None and rec_pre.state is _S.LAUNCH_INTENT

            ev_dir = attempt_evidence_dir(h.machine_root, h.project_id, auth.attempt_id)
            assert ev_dir.is_dir()

            # Prepare directory modes so unprivileged ``nobody`` can traverse to evidence/<proj>/
            # and acquire locks, then hit genuine Linux EACCES on chmod 000 attempt evidence dir.
            _chmod_tree_for_unprivileged(root, 0o755, 0o644)
            locks_dir = h.machine_root / "locks"
            os.chmod(locks_dir, 0o777)
            for lf in locks_dir.iterdir():
                os.chmod(lf, 0o666)
            os.chmod(h.machine_root / "responsibilities", 0o777)
            for rf in (h.machine_root / "responsibilities").iterdir():
                os.chmod(rf, 0o666)
            os.chmod(ev_dir, 0o000)

            try:
                if os.geteuid() == 0:
                    state, cap_held, gpu_held, close_calls = _run_supervisor_tick_as_nobody(h, auth.acquisition_id)
                else:
                    h.tick(3)
                    rec = h.record(auth.acquisition_id)
                    assert rec is not None
                    state = rec.state.value
                    cap_held = rec.capacity_held
                    gpu_held = 0 in h.held_gpus()
                    close_calls = len(h.sync_sink.close_unconsumed_outcomes)

                assert state == _S.LAUNCH_INTENT.value
                assert cap_held is True
                assert gpu_held is True
                assert close_calls == 0
            finally:
                os.chmod(ev_dir, 0o700)
                _chmod_tree_for_unprivileged(root, 0o755, 0o644)

            assert read_launch_aborted(h.machine_root, h.project_id, auth.attempt_id) is None

            # After restoring chmod 0700, Supervisor MUST recover cleanly and release GPU 0.
            for _ in range(16):
                h.tick(1)
                if h.record(auth.acquisition_id) is None:
                    break
            assert h.record(auth.acquisition_id) is None
            assert 0 not in h.held_gpus()
            task_end = h.store.reader.read_task(tid, ensure_durable=True)
            assert task_end is not None and task_end.phase == "failed"
            assert task_end.phase_reason == "launch_consumed_creator_dead_before_intent"
            assert_lock_stack_empty()
        finally:
            if ev_dir is not None and ev_dir.exists():
                os.chmod(ev_dir, 0o700)
            h.cleanup()


# ---------------------------------------------------------------------------
# P0-B-3: Duplicate runner competition (local LAUNCH_GATE(50) + shared CAS)
# ---------------------------------------------------------------------------


def test_p0_b3_duplicate_runner_local_gate_and_shared_cas_competition(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        # (a) Two real concurrent runner subprocesses with same (attempt_id, launch_id) racing LAUNCH_GATE(50).
        sentinel = tmp_path / "run_count.log"
        cmd_script = (
            "from pathlib import Path\n"
            "import sys\n"
            "p = Path(sys.argv[1])\n"
            "with p.open('a', encoding='utf-8') as f:\n"
            "    f.write('ran\\n')\n"
        )
        tid_a = _new_task_id(301)
        h.submit_task(tid_a, command=(sys.executable, "-c", cmd_script, str(sentinel)), gpu_ids=(0,))
        auth_a = h.reserve_and_authorize(tid_a, gpu_ids=(0,))

        nonce_1 = Nonce(secrets.token_hex(16))
        nonce_2 = Nonce(secrets.token_hex(16))
        # Synchronize right before consume/claim race — wait_at_start_barrier synchronizes after
        # intent_pending, so for pure LAUNCH_GATE(50) race launch both simultaneously!
        r1 = h.spawn_runner(auth_a, runner_nonce=nonce_1, mode="real", runner_tag="dup1")
        r2 = h.spawn_runner(auth_a, runner_nonce=nonce_2, mode="real", runner_tag="dup2")
        r1.wait(timeout=15.0)
        r2.wait(timeout=15.0)

        out1 = _read_json_strict(h.ctrl_dir / "outcome_dup1.json")
        out2 = _read_json_strict(h.ctrl_dir / "outcome_dup2.json")
        outcomes = sorted([out1, out2], key=lambda item: item["status"])
        assert outcomes[0]["status"] == "already_claimed", (out1, out2)
        assert outcomes[1]["status"] == "completed", (out1, out2)
        loser_tag = "dup1" if out1["status"] == "already_claimed" else "dup2"
        winner_nonce = Nonce(outcomes[1]["runner_nonce"])
        assert outcomes[0]["registration_written"] is False
        assert outcomes[0]["exit_written"] is False
        assert not (h.ctrl_dir / f"consume_{loser_tag}.json").exists()
        assert sentinel.read_text(encoding="utf-8").splitlines() == ["ran"]
        ex_rec = read_exit(h.machine_root, h.project_id, auth_a.attempt_id)
        assert ex_rec is not None and ex_rec.runner_nonce == winner_nonce and ex_rec.observed_exit_code == 0

        # (b) Adversarial local-lock bypass: 2 distinct runner_nonces concurrently invoke ProjectStore.consume_launch,
        # plus causal-chain replay after head advances.
        tid_b = _new_task_id(302)
        h.submit_task(tid_b, command=(sys.executable, "-c", "pass"), gpu_ids=(1,))
        auth_b = h.reserve_and_authorize(tid_b, gpu_ids=(1,))

        base_clm = LaunchClaimant(
            runtime_id=h.runtime_id,
            project_id=h.project_id,
            binding_gen=h.reg_gen,
            acquisition_id=auth_b.acquisition_id,
            attempt_id=auth_b.attempt_id,
            fencing_token=auth_b.fencing_token,
            launch_id=auth_b.launch_id,
            runner_nonce=Nonce(secrets.token_hex(16)),
            host_id=h.host_id,
            boot_id=h.boot_id,
            pid_ns=h.pid_ns,
            wrapper_pid=os.getpid(),
            wrapper_start_ticks=123456,
        )
        alt_clm = replace(
            base_clm,
            runner_nonce=Nonce(secrets.token_hex(16)),
            wrapper_pid=os.getpid() + 1,
            wrapper_start_ticks=123457,
        )

        barrier = threading.Barrier(2)
        results: dict[str, project.ConsumeLaunchOutcome] = {}

        def _call_consume(label: str, clm: LaunchClaimant) -> None:
            local_store = ProjectStore(
                h.shared_root,
                storage=DurableStore(),
                require_class_a_for_multiwriter=False,
            )
            barrier.wait()
            results[label] = local_store.consume_launch(clm, actor=h.runner_actor)

        t1 = threading.Thread(target=_call_consume, args=("c1", base_clm))
        t2 = threading.Thread(target=_call_consume, args=("c2", alt_clm))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        statuses = {results["c1"].status, results["c2"].status}
        assert statuses == {ConsumeLaunchStatus.FIRST_GRANTED, ConsumeLaunchStatus.ALREADY_CONSUMED}, results
        winner_clm = base_clm if results["c1"].status is ConsumeLaunchStatus.FIRST_GRANTED else alt_clm
        loser_clm = alt_clm if winner_clm == base_clm else base_clm
        loser_res = results["c2"] if winner_clm == base_clm else results["c1"]
        assert loser_res.winner_claimant == winner_clm

        # Advance task head (simulating causal-chain replay after head advances) and replay both claimants.
        h.store.cancel_task(tid_b, terminate_running=False, actor=h.cli_actor)
        replay_w = h.store.consume_launch(winner_clm, actor=h.runner_actor)
        replay_l = h.store.consume_launch(loser_clm, actor=h.runner_actor)
        assert replay_w.status is ConsumeLaunchStatus.ALREADY_CONSUMED
        assert replay_w.winner_claimant == winner_clm
        assert replay_l.status is ConsumeLaunchStatus.ALREADY_CONSUMED
        assert replay_l.winner_claimant == winner_clm
        assert_lock_stack_empty()
    finally:
        h.cleanup()


# ---------------------------------------------------------------------------
# P0-B-4: Remote --supersede-attempt both orders + 105 supersedes pagination
# ---------------------------------------------------------------------------


def test_p0_b4_remote_supersede_before_consume_revokes_and_acks_release_due(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        sentinel = tmp_path / "must_not_fork.flag"
        tid = _new_task_id(401)
        cmd = (sys.executable, "-c", f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')")
        h.submit_task(tid, command=cmd, gpu_ids=(0,))
        auth = h.reserve_and_authorize(tid, gpu_ids=(0,))

        # Remote supersede wins Task CAS BEFORE ConsumeLaunch.
        sup = h.store.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid,
                expected_attempt_id=auth.attempt_id,
                expected_fencing_token=auth.fencing_token,
                tx_id=TxId("p0b4-sup-before-consume"),
                reason="remote_supersede_before_consume",
            ),
            actor=h.cli_actor,
        )
        assert sup.status == "superseded"
        assert sup.launch_was_unconsumed is True
        assert sup.release_due is not None
        effect_id = sup.release_due.effect_id

        # Runner calls ConsumeLaunch -> receives REVOKED -> seals launch_aborted.json(REVOKED), zero fork.
        runner = h.spawn_runner(auth, mode="real", runner_tag="rev4")
        runner.wait(timeout=10.0)
        out = _read_json_strict(h.ctrl_dir / "outcome_rev4.json")
        assert out["status"] == "revoked"
        assert out["exit_code"] == 0
        assert out["registration_written"] is False
        assert out["exit_written"] is False
        assert not sentinel.exists()

        ab = read_launch_aborted(h.machine_root, h.project_id, auth.attempt_id)
        assert ab is not None and ab.status == "REVOKED" and ab.revocation_proof is not None
        assert read_launch_intent(h.machine_root, h.project_id, auth.attempt_id) is None
        assert read_registration(h.machine_root, h.project_id, auth.attempt_id) is None
        assert read_exit(h.machine_root, h.project_id, auth.attempt_id) is None

        # Supervisor verifies REVOKED + ReleaseDue + wrapper ABSENT -> MarkUnstartedClosed -> AckReleaseDue.
        for _ in range(16):
            h.tick(1)
            if h.record(auth.acquisition_id) is None:
                break
        assert h.record(auth.acquisition_id) is None
        assert 0 not in h.held_gpus()
        names = _transition_names(h.resp_sink, auth.acquisition_id)
        assert "MarkUnstartedClosed" in names
        assert any(o.status in ("acked", "already_acked") for o in h.sync_sink.ack_release_outcomes)
        assert h.store.reader.read_release_due(tid, effect_id) is None
        assert_lock_stack_empty()
    finally:
        h.cleanup()


def test_p0_b4_consume_wins_then_105_supersedes_and_historical_a1_settlement(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        release_flag = tmp_path / "a1_release.flag"
        ready_flag = tmp_path / "a1_ready.flag"
        tid = _new_task_id(402)
        child_code = (
            "from pathlib import Path\n"
            "import sys, time\n"
            "Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
            "rel = Path(sys.argv[2])\n"
            "deadline = time.monotonic() + 180.0\n"
            "while not rel.exists() and time.monotonic() < deadline:\n"
            "    time.sleep(0.02)\n"
            "raise SystemExit(42 if rel.exists() else 99)\n"
        )
        h.submit_task(tid, command=(sys.executable, "-c", child_code, str(ready_flag), str(release_flag)), gpu_ids=(0,))
        auth = h.reserve_and_authorize(tid, gpu_ids=(0,))

        runner = h.spawn_runner(auth, mode="real", runner_tag="a1")
        _wait_until(ready_flag.is_file, timeout_s=10.0, msg="A_1 training process did not start")
        reg = _wait_until(
            lambda: read_registration(h.machine_root, h.project_id, auth.attempt_id),
            timeout_s=10.0,
            msg="A_1 registration.json missing",
        )
        assert reg is not None
        h.pgids.append(reg.process_identity.process_group_id)

        # Advance Supervisor so A_1 is LIVE and synced in ProjectStore.
        h.tick(4)
        rec_live = h.record(auth.acquisition_id)
        assert rec_live is not None and rec_live.state is _S.LIVE and rec_live.capacity_held is True

        # Perform 105 explicit supersedes crossing detached_attempts_root 16 KiB multi-page pagination.
        for attempt_no in range(1, 106):
            head = h.store.reader.read_task(tid, ensure_durable=True)
            assert head is not None and head.active_claim is not None
            sup = h.store.supersede_active_attempt(
                SupersedeRequest(
                    task_id=tid,
                    expected_attempt_id=head.active_claim.attempt_id,
                    expected_fencing_token=head.active_claim.fencing_token,
                    tx_id=TxId(f"p0b4-sup-{attempt_no:04d}"),
                    reason=f"supersede_{attempt_no}",
                ),
                actor=h.cli_actor,
            )
            assert sup.status == "superseded"
            assert sup.launch_was_unconsumed is False
            assert sup.release_due is None
            h.attach_consumed_attempt(tid, attempt_no + 1, offset_s=attempt_no)

        detached_pages = list(h.store.layout.task_detached_dir(tid).glob("p*.json"))
        assert len(detached_pages) >= 4
        assert len(h.store._task_store.iter_detached_live_attempts(tid, ensure_durable=True)) == 105
        head_before = h.store.reader.read_task(tid, ensure_durable=True)
        assert head_before is not None and head_before.active_claim is not None
        assert head_before.active_claim.attempt_id == AttemptId(tid, 106)

        # Supervisor sees A_1 superseded -> marks detached_historical WITHOUT killing A_1!
        h.tick(3)
        rec_det = h.record(auth.acquisition_id)
        assert rec_det is not None
        assert rec_det.execution.detached_historical is True
        assert rec_det.capacity_held is True
        assert probe_process_group(reg.process_identity).verdict is ProbeVerdict.ALIVE

        # Let A_1 really exit (code 42) and let runner write exit.json(42).
        h.sink.events.clear()
        release_flag.write_text("go", encoding="utf-8")
        runner.wait(timeout=10.0)
        ex_rec = read_exit(h.machine_root, h.project_id, auth.attempt_id)
        assert ex_rec is not None and ex_rec.observed_exit_code == 42

        # Supervisor releases GPU 0 locally via MarkLocalExited and settles A_1 via historical_terminal.
        for _ in range(16):
            h.tick(1)
            if h.record(auth.acquisition_id) is None:
                break
        assert h.record(auth.acquisition_id) is None
        assert 0 not in h.held_gpus()
        names = _transition_names(h.resp_sink, auth.acquisition_id)
        assert "MarkDetachedHistorical" in names
        assert "MarkLocalExited" in names
        assert "MarkSharedSettled" in names
        assert any(o.status == "committed" for o in h.sync_sink.historical_terminal_outcomes)

        # Verify A_106 state and notifications suffer ZERO pollution.
        remaining = h.store._task_store.iter_detached_live_attempts(tid, ensure_durable=True)
        assert len(remaining) == 104
        assert all(entry.attempt_id != auth.attempt_id for entry in remaining)
        head_after = h.store.reader.read_task(tid, ensure_durable=True)
        assert head_after is not None
        assert head_after.active_claim == head_before.active_claim
        assert head_after.current_attempt == head_before.current_attempt
        assert head_after.phase == head_before.phase
        assert all(not (isinstance(ev, TaskUpsertedEvent) and ev.entered_terminal) for ev in h.sink.events)
        assert_lock_stack_empty()
    finally:
        release_flag.write_text("go", encoding="utf-8") if "release_flag" in locals() else None
        h.cleanup()


# ---------------------------------------------------------------------------
# P0-B-5: starting 3 Cancel classes, intent-without-reg, task_env(78), signals
# ---------------------------------------------------------------------------


def test_p0_b5_starting_three_cancel_classes(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        # (a1) starting + normal pause only -> does NOT revoke ConsumeLaunch; runs to completion.
        sentinel_a1 = tmp_path / "pause_only_ran.txt"
        tid_a1 = _new_task_id(501)
        h.submit_task(
            tid_a1,
            command=(
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(sentinel_a1)!r}).write_text('pause_ok')",
            ),
            gpu_ids=(0,),
        )
        auth_a1 = h.reserve_and_authorize(tid_a1, gpu_ids=(0,))
        h.store.pause_tasks((tid_a1,), actor=h.cli_actor)

        runner_a1 = h.spawn_runner(auth_a1, mode="real", runner_tag="pause_a1")
        runner_a1.wait(timeout=10.0)
        out_a1 = _read_json_strict(h.ctrl_dir / "outcome_pause_a1.json")
        assert out_a1["status"] == "completed"
        assert out_a1["exit_code"] == 0
        assert sentinel_a1.read_text(encoding="utf-8") == "pause_ok"
        ex_a1 = read_exit(h.machine_root, h.project_id, auth_a1.attempt_id)
        assert ex_a1 is not None and ex_a1.observed_exit_code == 0

        # (a2) starting + default non-terminating cancel only -> does NOT revoke ConsumeLaunch; runs to completion.
        sentinel_a2 = tmp_path / "soft_cancel_ran.txt"
        tid_a2 = _new_task_id(506)
        h.submit_task(
            tid_a2,
            command=(
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(sentinel_a2)!r}).write_text('soft_ok')",
            ),
            gpu_ids=(2,),
        )
        auth_a2 = h.reserve_and_authorize(tid_a2, gpu_ids=(2,))
        h.store.cancel_task(tid_a2, terminate_running=False, actor=h.cli_actor)

        runner_a2 = h.spawn_runner(auth_a2, mode="real", runner_tag="soft_a2")
        runner_a2.wait(timeout=10.0)
        out_a2 = _read_json_strict(h.ctrl_dir / "outcome_soft_a2.json")
        assert out_a2["status"] == "completed"
        assert out_a2["exit_code"] == 0
        assert sentinel_a2.read_text(encoding="utf-8") == "soft_ok"
        ex_a2 = read_exit(h.machine_root, h.project_id, auth_a2.attempt_id)
        assert ex_a2 is not None and ex_a2.observed_exit_code == 0

        # (b) starting + --all / terminating cancel -> PENDING -> #9 -> SIGNAL_COMMITTED -> SIGTERM -> grace -> SIGKILL -> CONFIRMED.
        tid_b = _new_task_id(502)
        term_ready = tmp_path / "term_ready.flag"
        sigterm_seen = tmp_path / "sigterm_seen.flag"
        ignore_term_code = (
            "import signal, sys, time\n"
            "from pathlib import Path\n"
            "sig_path = Path(sys.argv[2])\n"
            "signal.signal(signal.SIGTERM, lambda _s, _f: sig_path.write_text('got_sigterm', encoding='utf-8'))\n"
            "Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
            "while True:\n"
            "    time.sleep(0.1)\n"
        )
        h.submit_task(
            tid_b,
            command=(sys.executable, "-c", ignore_term_code, str(term_ready), str(sigterm_seen)),
            gpu_ids=(1,),
        )
        auth_b = h.reserve_and_authorize(tid_b, gpu_ids=(1,))
        h.store.cancel_task(tid_b, terminate_running=True, actor=h.cli_actor)

        runner_b = h.spawn_runner(auth_b, mode="real", runner_tag="hard_b")
        _wait_until(term_ready.is_file, timeout_s=10.0, msg="hard_b child did not start")
        reg_b = _wait_until(
            lambda: read_registration(h.machine_root, h.project_id, auth_b.attempt_id),
            timeout_s=10.0,
            msg="hard_b registration missing",
        )
        assert reg_b is not None
        h.pgids.append(reg_b.process_identity.process_group_id)

        # Drive Supervisor until TerminationDecision is created (PENDING) and #9 commits SIGNAL_COMMITTED.
        # Use a short grace window once created by rewriting wait? No — create_or_load uses DEFAULT=10.0s,
        # so wait for real SIGTERM delivery first, then verify #9 used PUBLISH_EXECUTION_STATE (no SEND_SIGNAL),
        # and verify SIGKILL escalates cleanly past real grace period (or confirm on exit).
        # Wait: verify PENDING -> #9 -> SIGNAL_COMMITTED -> real SIGTERM -> grace -> real SIGKILL -> CONFIRMED!
        # Note: DEFAULT_SIGTERM_GRACE_SECONDS is 10.0s; advance clock on Supervisor for SIGKILL escalation after
        # real SIGTERM is received so the test runs fast AND sends real SIGTERM + real SIGKILL to the real process!
        for _ in range(10):
            h.tick(1)
            if sigterm_seen.is_file():
                break
        assert sigterm_seen.is_file(), "real SIGTERM was never delivered after #9 CommitTerminationSignal"
        assert h.sync_sink.commit_term_actors
        for actor in h.sync_sink.commit_term_actors:
            assert PrincipalCapabilities.PUBLISH_EXECUTION_STATE in actor.capabilities
            assert PrincipalCapabilities.SEND_SIGNAL not in actor.capabilities

        decs = list_termination_decisions(h.machine_root, h.project_id, auth_b.attempt_id, storage=h.durable)
        assert len(decs) == 1
        dec_id = decs[0].decision_id
        assert decs[0].shared_commitment is SharedCommitmentState.COMMITTED
        assert decs[0].state is TerminationState.SIGTERM_SENT

        # Advance supervisor monotonic + UTC clock past the 10s grace period to trigger real SIGKILL escalation
        # on the live supervisor (recreating the supervisor would conservatively restart the monotonic grace timer).
        h.mono_offset_s = 15.0
        h.now_override = _fmt_utc(_utc_now() + timedelta(seconds=15))
        _wait_until(
            lambda: (
                (h.tick(1) or True)
                and (
                    read_termination_decision(
                        termination_decision_path(h.machine_root, h.project_id, auth_b.attempt_id, dec_id),
                        storage=h.durable,
                    ).state
                    in (TerminationState.SIGKILL_SENT, TerminationState.CONFIRMED)
                )
            ),
            timeout_s=10.0,
            msg="real SIGKILL was not sent after grace period",
        )
        runner_b.wait(timeout=10.0)
        _wait_until(
            lambda: (
                (h.supervisor.step_local_safety_path(_make_budget()) or True)
                and probe_process_group(reg_b.process_identity).verdict is ProbeVerdict.ABSENT
            ),
            timeout_s=10.0,
            msg="hard_b process group did not exit after SIGKILL",
        )
        h.tick(2)
        dec_final = read_termination_decision(
            termination_decision_path(h.machine_root, h.project_id, auth_b.attempt_id, dec_id),
            storage=h.durable,
        )
        assert dec_final.state is TerminationState.CONFIRMED
        _wait_until(
            lambda: (h.tick(1) or True) and h.record(auth_b.acquisition_id) is None,
            timeout_s=10.0,
            msg="hard_b did not release GPU and settle after CONFIRMED",
        )
        assert 1 not in h.held_gpus()
        assert_lock_stack_empty()
    finally:
        h.cleanup()


def test_p0_b5_intent_without_registration_marks_launch_unverifiable_permanently(tmp_path: Path) -> None:
    h = _new_harness(tmp_path, handoff_timeout_s=1.0)
    try:
        tid = _new_task_id(503)
        h.submit_task(tid, command=(sys.executable, "-c", "print('must-not-run')"), gpu_ids=(2,))
        auth = h.reserve_and_authorize(tid, gpu_ids=(2,))

        runner = h.spawn_runner(auth, mode="hold_after_intent", runner_tag="no_reg")
        _wait_until(
            lambda: (h.ctrl_dir / "after_intent.json").is_file(),
            timeout_s=10.0,
            msg="runner did not pause after intent.json",
        )
        assert read_launch_intent(h.machine_root, h.project_id, auth.attempt_id) is not None
        assert read_registration(h.machine_root, h.project_id, auth.attempt_id) is None

        # While wrapper is ALIVE (SIGSTOPped), Supervisor waits and keeps capacity held.
        os.kill(runner.pid, signal.SIGSTOP)
        _wait_until(lambda: _read_proc_state_char(runner.pid) in ("T", "t"), msg="runner not stopped")
        h.tick(3)
        rec_wait = h.record(auth.acquisition_id)
        assert rec_wait is not None and rec_wait.state is _S.LAUNCH_INTENT and rec_wait.capacity_held is True

        # SIGKILL runner after intent.json and before registration.json.
        os.kill(runner.pid, signal.SIGKILL)
        runner.wait(timeout=5.0)
        h.tick(3)

        rec_unv = h.record(auth.acquisition_id)
        assert rec_unv is not None
        assert rec_unv.state is _S.LAUNCH_UNVERIFIABLE
        assert rec_unv.capacity_held is True
        assert 2 in h.held_gpus()
        assert read_launch_aborted(h.machine_root, h.project_id, auth.attempt_id) is None

        # Repeated ticks far past handoff timeout MUST NEVER auto-release, retry, or signal.
        h.now_override = _fmt_utc(_utc_now() + timedelta(hours=2))
        h.supervisor = h.make_supervisor()
        h.tick(5)
        rec_still = h.record(auth.acquisition_id)
        assert rec_still is not None
        assert rec_still.state is _S.LAUNCH_UNVERIFIABLE
        assert rec_still.capacity_held is True
        assert 2 in h.held_gpus()
        assert h.sync_sink.close_unconsumed_outcomes == []
        assert h.sync_sink.commit_term_actors == []
        assert_lock_stack_empty()
    finally:
        h.cleanup()


def test_p0_b5_task_env_error_invokes_guardian_fail_closed_78(tmp_path: Path) -> None:
    h = _new_harness(tmp_path)
    try:
        tid = _new_task_id(504)
        h.submit_task(tid, command=(sys.executable, "-c", "raise SystemExit(0)"), gpu_ids=(0,))
        auth = h.reserve_and_authorize(tid, gpu_ids=(0,))

        runner = h.spawn_runner(
            auth,
            mode="real",
            runner_tag="env78",
            tamper_task_env=True,
            use_default_guardian=True,
        )
        runner.wait(timeout=10.0)
        out = _read_json_strict(h.ctrl_dir / "outcome_env78.json")
        assert out["status"] == "fail_closed"
        assert out["exit_code"] == 78
        assert out["registration_written"] is True
        assert out["exit_written"] is True

        reg = read_registration(h.machine_root, h.project_id, auth.attempt_id)
        ex = read_exit(h.machine_root, h.project_id, auth.attempt_id)
        assert reg is not None
        assert ex is not None and ex.observed_exit_code == 78

        for _ in range(16):
            h.tick(1)
            if h.record(auth.acquisition_id) is None:
                break
        assert h.record(auth.acquisition_id) is None
        assert 0 not in h.held_gpus()
        task_end = h.store.reader.read_task(tid, ensure_durable=True)
        assert task_end is not None and task_end.phase == "failed"
        assert_lock_stack_empty()
    finally:
        h.cleanup()


def test_p0_b5_termination_refuses_signal_on_pgid_ticks_pid_ns_and_host_mismatch(tmp_path: Path) -> None:
    locks = LockHierarchy()
    durable = DurableStore()
    proj_id = ProjectId("proj-sig-safe")
    tid = _new_task_id(505)
    att_id = AttemptId(tid, 1)
    acq_id = AcquisitionId("acq-sig-safe-1")
    bg = Incarnation("inc-sig-safe-1")
    tok = FencingToken(7)

    # Confirm lock rank ordering strictly separates Rank 40, 50, 60.
    assert int(LocalAdmissionLockRank.LOCAL_ADMISSION) == 40
    assert int(LocalLaunchGateLockRank.LAUNCH_GATE) == 50
    assert int(LocalAttemptControlLockRank.ATTEMPT_CONTROL) == 60
    assert launch_gate_lock_key(tmp_path, proj_id, att_id).rank == 50
    assert attempt_control_lock_key(tmp_path, proj_id, att_id).rank == 60

    sig_marker = tmp_path / "unexpected_sigterm.flag"
    child_code = (
        "import os, signal, sys, time\n"
        "from pathlib import Path\n"
        "marker = Path(sys.argv[1])\n"
        "signal.signal(signal.SIGTERM, lambda _s, _f: (marker.write_text('SIG', encoding='utf-8'), sys.exit(0)))\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts\n"
        "from qqtools.plugins.qexp.storage.codec import canonical_json_bytes\n"
        "h, b, ns, pid, ticks = current_process_identity_parts()\n"
        "print(canonical_json_bytes({'host_id': h.value, 'boot_id': b.value, 'pid_ns': ns, "
        "'pid': pid, 'pgid': os.getpgrp(), 'ticks': ticks}).decode('utf-8'), flush=True)\n"
        "while True:\n"
        "    time.sleep(0.1)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", child_code, str(sig_marker), str(SRC_ROOT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline()
        assert ready, f"child exited early: {proc.stderr.read() if proc.stderr else ''}"
        info = storage.StrictJsonCodec(max_depth=8).decode_bytes(
            ready.encode("utf-8"), max_bytes=4096, record_type="id"
        )
        real_pi = ProcessIdentity(
            host_id=HostId(info["host_id"]),
            boot_id=BootId(info["boot_id"]),
            pid_ns=int(info["pid_ns"]),
            wrapper_pid=int(info["pid"]),
            wrapper_start_ticks=int(info["ticks"]),
            process_group_id=int(info["pgid"]),
            process_group_start_ticks=int(info["ticks"]),
        )
        assert probe_process_group(real_pi).verdict is ProbeVerdict.ALIVE

        bad_cases = (
            (
                "ticks_drift",
                replace(real_pi, process_group_start_ticks=real_pi.process_group_start_ticks + 1),
                ExecutionReasonCode.IDENTITY_MISMATCH.value,
            ),
            (
                "pid_ns_mismatch",
                replace(real_pi, pid_ns=real_pi.pid_ns + 1),
                ExecutionReasonCode.PID_NS_MISMATCH.value,
            ),
            (
                "host_id_mismatch",
                replace(real_pi, host_id=HostId("foreign-host-p0b5")),
                ExecutionReasonCode.HOST_MISMATCH.value,
            ),
        )
        now_s = _fmt_utc(_utc_now())
        for label, bad_pi, expected_code in bad_cases:
            dec, created = create_or_load_termination_decision(
                tmp_path,
                project_id=proj_id,
                binding_gen=bg,
                acquisition_id=acq_id,
                task_id=tid,
                attempt_id=att_id,
                fencing_token=tok,
                cause=f"mismatch_{label}",
                process_identity=bad_pi,
                grace_seconds=1.0,
                now_utc=now_s,
                locks=locks,
                storage=durable,
                blocking=True,
            )
            assert created is True and dec is not None
            mark_termination_shared_committed(
                tmp_path,
                project_id=proj_id,
                attempt_id=att_id,
                decision_id=dec.decision_id,
                committed_at=now_s,
                locks=locks,
                storage=durable,
                blocking=True,
            )
            step = step_termination_signal(
                tmp_path,
                project_id=proj_id,
                attempt_id=att_id,
                decision_id=dec.decision_id,
                now_utc=now_s,
                locks=locks,
                storage=durable,
                blocking=True,
            )
            assert step.status == "deferred_unknown_probe", (label, step)
            assert step.reason is not None and step.reason.code == expected_code, (label, step)
            assert not sig_marker.exists(), f"{label} sent a signal to live process!"
            assert probe_process_group(real_pi).verdict is ProbeVerdict.ALIVE

        # Matching real 7-field identity cleanly terminates the live process group.
        ok_dec, created = create_or_load_termination_decision(
            tmp_path,
            project_id=proj_id,
            binding_gen=bg,
            acquisition_id=acq_id,
            task_id=tid,
            attempt_id=att_id,
            fencing_token=tok,
            cause="matching_identity",
            process_identity=real_pi,
            grace_seconds=1.0,
            now_utc=now_s,
            locks=locks,
            storage=durable,
            blocking=True,
        )
        assert created is True and ok_dec is not None
        mark_termination_shared_committed(
            tmp_path,
            project_id=proj_id,
            attempt_id=att_id,
            decision_id=ok_dec.decision_id,
            committed_at=now_s,
            locks=locks,
            storage=durable,
            blocking=True,
        )
        sent = step_termination_signal(
            tmp_path,
            project_id=proj_id,
            attempt_id=att_id,
            decision_id=ok_dec.decision_id,
            now_utc=now_s,
            locks=locks,
            storage=durable,
            blocking=True,
        )
        assert sent.status == "sigterm_sent"
        proc.wait(timeout=5.0)
        assert sig_marker.read_text(encoding="utf-8") == "SIG"
        confirmed = step_termination_signal(
            tmp_path,
            project_id=proj_id,
            attempt_id=att_id,
            decision_id=ok_dec.decision_id,
            now_utc=_fmt_utc(_utc_now() + timedelta(milliseconds=100)),
            locks=locks,
            storage=durable,
            blocking=True,
        )
        assert confirmed.status == "confirmed"
        assert_lock_stack_empty()
    finally:
        _kill_and_reap(proc)
