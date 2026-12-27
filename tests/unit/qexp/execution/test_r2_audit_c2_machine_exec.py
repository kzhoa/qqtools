"""Regression tests for Round-2 Audit Track R2-C2: C2-1, C2-2, C2-8, C2-9, C2-10, S2-21."""

from __future__ import annotations

import json
import signal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp.execution import cleanup, env, evidence, guardian, reconciliation
from qqtools.plugins.qexp.execution.errors import EvidenceCorruptError
from qqtools.plugins.qexp.execution.ports import CommitTerminationSignalRequest
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult
from qqtools.plugins.qexp.execution.proofs import compute_termination_decision_id
from qqtools.plugins.qexp.execution.termination import SharedCommitmentState, TerminationDecision, TerminationState
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    Digest,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RuntimeId,
    TaskId,
    TxId,
    ValidationError,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MarkLocalExited,
    ProjectBinding,
    ProjectRegistry,
    RegistrySnapshot,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    WritersQuiescentProof,
)
from qqtools.plugins.qexp.machine.errors import RegistryError
from qqtools.plugins.qexp.machine.identity import MachineIdentity
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.storage.codec import canonical_json_digest
from qqtools.plugins.qexp.storage.errors import OsProbeError
from qqtools.plugins.qexp.storage.locks import LockHierarchy
from qqtools.plugins.qexp.storage.store import DurableStore

_T0 = "2026-12-24T12:00:00.000000Z"
_T1 = "2026-12-24T12:00:10.000000Z"
_R_STALE = RuntimeId("1" * 64)
_PROJ = ProjectId("proj-r2c2")
_MACHINE = MachineName("gpu-a")
_GEN1 = Incarnation("bind-gen-1")
_GEN2 = Incarnation("bind-gen-2")
_ACQ = AcquisitionId("acq-r2c2-001")
_TASK = TaskId.from_entropy(b"\x22" * 8)
_ATTEMPT = AttemptId(_TASK, 1)
_FENCING = FencingToken(5)
_LAUNCH = LaunchId("a" * 32)
_NONCE = Nonce("b" * 32)
_HOST = HostId("host-r2c2")
_BOOT = BootId("11111111-2222-4333-8444-555555555555")
_TX = TxId("tx-r2c2-001")
_ABSENT = ProcessProbeResult(
    verdict=ProbeVerdict.ABSENT,
    reason=ReasonRef("execution", "process_absent"),
    exact_state="exited_absent",
)
_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)


def _binding(
    *,
    runtime_id: RuntimeId,
    generation: Incarnation = _GEN1,
    shared_root: Path,
    runtime_root: Path,
    enabled: bool = False,
) -> ProjectBinding:
    return ProjectBinding(
        project_id=_PROJ,
        shared_root=str(shared_root),
        machine_name=_MACHINE,
        enabled=enabled,
        binding_generation=generation,
        runtime_id=runtime_id,
        runtime_root=str(runtime_root),
    )


def _init_identity(paths: MachinePaths, seed: str = "seed-r2c2") -> RuntimeId:
    paths.root.mkdir(parents=True, exist_ok=True)
    record = MachineIdentity(paths).load_or_initialize(now_iso=_T0, seed=seed)
    return record.runtime_id


def _claimant(runtime_id: RuntimeId = _R_STALE) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=runtime_id,
        project_id=_PROJ,
        binding_gen=_GEN1,
        attempt_id=_ATTEMPT,
        acquisition_id=_ACQ,
        fencing_token=_FENCING,
        launch_id=_LAUNCH,
        runner_nonce=_NONCE,
        host_id=_HOST,
        boot_id=_BOOT,
        pid_ns=4026531836,
        wrapper_pid=12340,
        wrapper_start_ticks=99,
    )


def _proc_identity() -> ProcessIdentity:
    return ProcessIdentity(
        host_id=_HOST,
        boot_id=_BOOT,
        pid_ns=4026531836,
        wrapper_pid=12340,
        wrapper_start_ticks=99,
        process_group_id=12345,
        process_group_start_ticks=100,
    )


def _write_spawn_failed(
    root: Path,
    *,
    project_id: ProjectId = _PROJ,
    attempt_id: AttemptId = _ATTEMPT,
    observed_exit_code: int = 127,
    kind: str = "launch_spawn_failed",
    dir_attempt_id: AttemptId | None = None,
) -> Path:
    target = evidence.launch_spawn_failed_path(root, project_id, dir_attempt_id or attempt_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "kind": kind,
                "project_id": project_id.value,
                "task_id": attempt_id.task_id.value,
                "attempt_id": attempt_id.value,
                "attempt_number": attempt_id.attempt_number,
                "acquisition_id": _ACQ.value,
                "fencing_token": _FENCING.value,
                "launch_id": _LAUNCH.value,
                "runner_nonce": _NONCE.value,
                "wrapper_pid": 12340,
                "wrapper_start_ticks": 99,
                "observed_exit_code": observed_exit_code,
                "errno": 2,
                "error_message": "No such file or directory",
                "created_at": _T0,
            }
        ),
        encoding="utf-8",
    )
    return target


def _make_record(
    state: LocalResponsibilityState,
    *,
    runtime_id: RuntimeId = _R_STALE,
    process_identity: ProcessIdentity | None = None,
    local_exited_at: str | None = None,
    local_exit_proof: dict[str, Any] | None = None,
    settlement: ResponsibilitySettlement | None = None,
    termination_decision_id: str | None = None,
) -> LocalResponsibilityRecord:
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ,
        rev=3,
        state=state,
        capacity_held=state is LocalResponsibilityState.LAUNCH_INTENT or state is LocalResponsibilityState.TERMINATING,
        created_at=_T0,
        updated_at=_T1,
        identity=ResponsibilityIdentity(
            runtime_id=runtime_id,
            machine_name=_MACHINE,
            project_id=_PROJ,
            shared_root="/shared/proj",
            binding_generation=_GEN1,
            task_id=_TASK,
            group_name=None,
            attempt_id=_ATTEMPT,
            attempt_number=1,
            fencing_token=_FENCING,
        ),
        resources=ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=1,
            group_worker_set_epoch=1,
            worker_state_epoch=1,
        ),
        send_gate=ResponsibilitySendGate(tx_id=None),
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH,
            launch_claimant=_claimant(runtime_id),
            process_identity=process_identity,
            process_created_at=_T0 if process_identity is not None else None,
            local_exited_at=local_exited_at,
            local_exit_proof=local_exit_proof,
            termination_decision_id=termination_decision_id,
            termination_reason="cancel_request" if termination_decision_id else None,
            termination_requested_at=_T0 if termination_decision_id else None,
        ),
        settlement=settlement or ResponsibilitySettlement(),
        cleanup_receipt=None,
    )


# ---------------------------------------------------------------------------
# C2-1: upsert_binding runtime identity, generation, replacement, and prior CAS
# ---------------------------------------------------------------------------


def test_c2_1_upsert_fails_closed_on_missing_or_mismatched_identity_and_replacement(tmp_path: Path) -> None:
    rt = tmp_path / "machine"
    shared = tmp_path / "shared"
    shared.mkdir()
    paths = MachinePaths(rt, allow_volatile_for_test=True)
    reg = ProjectRegistry(paths)

    # Missing identity.json fails closed.
    b_stale = _binding(runtime_id=_R_STALE, shared_root=shared, runtime_root=rt)
    with pytest.raises(RegistryError) as exc_info:
        reg.upsert_binding(b_stale)
    assert exc_info.value.code == "identity_missing"

    # Initialize valid identity.json + current-generation.json.
    current_rid = _init_identity(paths, seed="seed-current")

    # Missing current-generation.json fails closed.
    saved_gen = paths.current_generation_file.read_text(encoding="utf-8")
    paths.current_generation_file.unlink()
    b_current = _binding(runtime_id=current_rid, shared_root=shared, runtime_root=rt)
    with pytest.raises(RegistryError) as exc_info:
        reg.upsert_binding(b_current)
    assert exc_info.value.code == "current_generation_missing"
    paths.current_generation_file.write_text(saved_gen, encoding="utf-8")

    # Stale runtime_id rejected.
    with pytest.raises(RegistryError) as exc_info:
        reg.upsert_binding(b_stale)
    assert exc_info.value.code == "cas_conflict"

    # Active replacement transaction rejected.
    paths.replacement_transaction_file.write_text(
        json.dumps({"schema_version": 2, "stage": "archived", "new_runtime_id": current_rid.value}),
        encoding="utf-8",
    )
    with pytest.raises(RegistryError) as exc_info:
        reg.upsert_binding(b_current)
    assert exc_info.value.code == "identity_replacement_active"


def test_c2_1_upsert_expect_absent_and_expected_prior_binding(tmp_path: Path) -> None:
    rt = tmp_path / "machine"
    shared = tmp_path / "shared"
    shared.mkdir()
    paths = MachinePaths(rt, allow_volatile_for_test=True)
    current_rid = _init_identity(paths, seed="seed-cas")
    reg = ProjectRegistry(paths)

    b1 = _binding(runtime_id=current_rid, generation=_GEN1, shared_root=shared, runtime_root=rt, enabled=False)
    snap1 = reg.upsert_binding(b1, expect_absent=True)
    assert isinstance(snap1, RegistrySnapshot)

    with pytest.raises(RegistryError) as exc_info:
        reg.upsert_binding(b1, expect_absent=True)
    assert exc_info.value.code == "cas_conflict"

    b_wrong_prior = _binding(
        runtime_id=current_rid, generation=_GEN2, shared_root=shared, runtime_root=rt, enabled=False
    )
    b_next = _binding(runtime_id=current_rid, generation=_GEN2, shared_root=shared, runtime_root=rt, enabled=True)
    with pytest.raises(RegistryError) as exc_info:
        reg.upsert_binding(b_next, expected_prior_binding=b_wrong_prior)
    assert exc_info.value.code == "cas_conflict"

    snap2 = reg.upsert_binding(b_next, expected_prior_binding=b1)
    assert isinstance(snap2, RegistrySnapshot)
    assert snap2.bindings[0].binding_generation == _GEN2
    assert snap2.bindings[0].enabled is True


# ---------------------------------------------------------------------------
# C2-2: set_enabled / remove_binding exact binding fencing across reused rev
# ---------------------------------------------------------------------------


def test_c2_2_reused_revision_rejected_with_expected_binding(tmp_path: Path) -> None:
    rt = tmp_path / "machine"
    shared = tmp_path / "shared"
    shared.mkdir()
    paths = MachinePaths(rt, allow_volatile_for_test=True)
    current_rid = _init_identity(paths, seed="seed-successor")
    reg = ProjectRegistry(paths)

    b_old_snapshot = _binding(runtime_id=_R_STALE, generation=_GEN1, shared_root=shared, runtime_root=rt, enabled=False)
    b_successor = _binding(runtime_id=current_rid, generation=_GEN2, shared_root=shared, runtime_root=rt, enabled=True)
    snap = reg.upsert_binding(b_successor)
    assert isinstance(snap, RegistrySnapshot)
    reused_rev = ExpectedRevision(snap.revision)

    with pytest.raises(RegistryError) as exc_info:
        reg.set_enabled(
            _PROJ,
            False,
            expected_machine_name=_MACHINE,
            expected_revision=reused_rev,
            expected_binding=b_old_snapshot,
        )
    assert exc_info.value.code == "cas_conflict"

    with pytest.raises(RegistryError) as exc_info:
        reg.remove_binding(_PROJ, expected_revision=reused_rev, expected_binding=b_old_snapshot)
    assert exc_info.value.code == "cas_conflict"

    # Typed binding_blocker_probe receives the locked current binding with no arity reflection.
    seen_locked: list[ProjectBinding] = []

    def _probe_locked(locked: ProjectBinding) -> tuple[ReasonRef, ...]:
        seen_locked.append(locked)
        return (ReasonRef("machine", "binding_still_enabled"),) if locked.enabled else ()

    with pytest.raises(RegistryError) as exc_info:
        reg.remove_binding(
            _PROJ,
            binding_blocker_probe=_probe_locked,
            expected_revision=reused_rev,
            expected_binding=b_successor,
        )
    assert exc_info.value.code == "binding_has_blockers"
    assert seen_locked == [b_successor]

    # Existing 1-arg blocker_probe(project_id) remains supported.
    seen_pids: list[ProjectId] = []
    removed = reg.remove_binding(
        _PROJ,
        blocker_probe=lambda pid: (seen_pids.append(pid), ())[1],
        expected_revision=reused_rev,
        expected_binding=b_successor,
    )
    assert isinstance(removed, tuple)
    assert removed[1] == b_successor
    assert seen_pids == [_PROJ]


# ---------------------------------------------------------------------------
# C2-8: full spawn-failure -> reconciliation -> receipt -> bounded cleanup
# ---------------------------------------------------------------------------


def test_c2_8_spawn_failed_full_lifecycle_to_retirement(tmp_path: Path) -> None:
    root = tmp_path / "machine"
    intent_rec = evidence.LaunchIntentRecord(
        claimant=_claimant(),
        task_id=_TASK,
        attempt_number=1,
        assigned_gpus=(),
        is_cpu_only=True,
        command=("nonexistent-binary",),
        working_directory="/tmp",
        consume_winner_proof={
            "cell_incarnation": "inc-1",
            "rev": 1,
            "tx_id": _TX.value,
            "commit_nonce": "nonce-1",
        },
        created_at=_T0,
    )
    evidence.write_launch_intent(root, intent_rec)
    _write_spawn_failed(root, observed_exit_code=127)

    parsed = evidence.read_launch_spawn_failed(root, _PROJ, _ATTEMPT)
    assert parsed is not None
    assert parsed["kind"] == "launch_spawn_failed"

    # Reconcile from LAUNCH_INTENT -> emits MarkLocalExited with spawn_failed=True.
    launch_rec = _make_record(LocalResponsibilityState.LAUNCH_INTENT)
    plan = reconciliation.plan_attempt_reconciliation(
        launch_rec,
        evidence=reconciliation.EvidenceBundle(intent=intent_rec, spawn_failed=parsed),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=reconciliation.SharedAttemptObservation(observed=True),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T1,
    )
    exit_actions = [
        a
        for a in plan.actions
        if isinstance(a, reconciliation.SubmitResponsibilityTransition) and isinstance(a.transition, MarkLocalExited)
    ]
    assert len(exit_actions) == 1
    assert exit_actions[0].transition.exit_proof["spawn_failed"] is True

    # Build cleanup receipt after SHARED_SETTLED.
    settled_rec = _make_record(
        LocalResponsibilityState.SHARED_SETTLED,
        local_exited_at=_T1,
        local_exit_proof=exit_actions[0].transition.exit_proof,
        settlement=ResponsibilitySettlement(
            shared_outcome="failed",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="ref-spawn-failed",
            shared_proof_digest=Digest(canonical_json_digest(dict(parsed))),
            shared_settled_at=_T1,
        ),
    )
    receipt = cleanup.build_cleanup_receipt(
        settled_rec,
        receipt_id="rcpt-spawn-failed-001",
        issued_at=_T1,
        issued_by_principal="live_agent",
        writers_quiescent_proof=WritersQuiescentProof(
            host_id=_HOST,
            boot_id=_BOOT,
            pgid_absent_verified=True,
            wrapper_absent_verified=True,
            launch_gate_sealed_or_consumed=True,
            verified_at=_T1,
        ),
        machine_root=root,
        probe_wrapper_fn=lambda _c: _ABSENT,
        probe_pgid_fn=lambda _p: _ABSENT,
    )
    assert receipt.receipt_id == "rcpt-spawn-failed-001"

    # Bounded deletion retires both launch_spawn_failed.json and intent.json.
    locks = LockHierarchy()
    store = DurableStore()
    slice1 = cleanup.delete_attempt_evidence_slice(
        root,
        _PROJ,
        _ATTEMPT,
        locks=locks,
        storage=store,
        max_files=1,
        probe_wrapper_fn=lambda _c: _ABSENT,
        probe_pgid_fn=lambda _p: _ABSENT,
    )
    assert slice1.status == "in_progress"
    assert slice1.deleted_files == 1
    assert slice1.remaining_files == 1

    slice2 = cleanup.delete_attempt_evidence_slice(
        root,
        _PROJ,
        _ATTEMPT,
        locks=locks,
        storage=store,
        max_files=1,
        probe_wrapper_fn=lambda _c: _ABSENT,
        probe_pgid_fn=lambda _p: _ABSENT,
    )
    assert slice2.status == "deleted"
    assert slice2.deleted_files == 1
    assert slice2.dir_removed is True
    assert not evidence.attempt_evidence_dir(root, _PROJ, _ATTEMPT).exists()


def test_c2_8_spawn_failed_identity_mismatch_blocks_as_corrupt(tmp_path: Path) -> None:
    root = tmp_path / "machine"
    other_attempt = AttemptId(_TASK, 2)
    _write_spawn_failed(root, attempt_id=other_attempt, dir_attempt_id=_ATTEMPT)
    with pytest.raises(EvidenceCorruptError):
        evidence.read_launch_spawn_failed(root, _PROJ, _ATTEMPT)

    locks = LockHierarchy()
    store = DurableStore()
    outcome = cleanup.delete_attempt_evidence_slice(
        root,
        _PROJ,
        _ATTEMPT,
        locks=locks,
        storage=store,
        probe_wrapper_fn=lambda _c: _ABSENT,
        probe_pgid_fn=lambda _p: _ABSENT,
    )
    assert outcome.status == "blocked_corrupt"
    assert evidence.launch_spawn_failed_path(root, _PROJ, _ATTEMPT).exists()


# ---------------------------------------------------------------------------
# C2-9: guardian fails closed on subreaper error and does final reap on drain
# ---------------------------------------------------------------------------


def test_c2_9_guardian_subreaper_fail_closed_and_final_reap(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    def _failing_subreaper() -> None:
        events.append("subreaper_fail")
        raise OsProbeError("PR_SET_CHILD_SUBREAPER unsupported")

    class _FakeProc:
        pid = 99999

        def wait(self) -> int:
            events.append("wait")
            return 0

    def _fake_popen(*_args: Any, **_kwargs: Any) -> _FakeProc:
        events.append("popen")
        return _FakeProc()

    orig_drain = guardian._drain_process_group
    monkeypatch.setattr(guardian, "set_child_subreaper", _failing_subreaper)
    monkeypatch.setattr(guardian, "_ensure_session_leader", lambda: 111)
    monkeypatch.setattr(guardian, "arm_parent_death_signal", lambda _ppid, _sig: True)
    monkeypatch.setattr(guardian.os, "getppid", lambda: 42)
    monkeypatch.setattr(guardian.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(guardian, "_drain_process_group", lambda _pgid: events.append("drain"))
    monkeypatch.setattr(signal, "pthread_sigmask", lambda _how, _mask: set())

    rc_fail = guardian.run_guardian(["echo", "ok"], expected_runner_pid=42, target_env={"PATH": "/bin"})
    assert rc_fail == guardian.EX_CONFIG
    assert events == ["subreaper_fail"]

    events.clear()
    monkeypatch.setattr(guardian, "set_child_subreaper", lambda: events.append("subreaper_ok"))
    rc_ok = guardian.run_guardian(["echo", "ok"], expected_runner_pid=42, target_env={"PATH": "/bin"})
    assert rc_ok == 0
    assert events.index("subreaper_ok") < events.index("popen")

    reap_calls = 0

    def _fake_reap() -> None:
        nonlocal reap_calls
        reap_calls += 1

    monkeypatch.setattr(guardian, "_reap_adopted_children", _fake_reap)
    monkeypatch.setattr(guardian, "_list_surviving_pgid_members", lambda _pgid, _self: [])
    orig_drain(111)
    assert reap_calls == 2


# ---------------------------------------------------------------------------
# C2-10: CommitTerminationSignalRequest carries exact process_identity
# ---------------------------------------------------------------------------


def test_c2_10_termination_signal_request_carries_process_identity() -> None:
    pi = _proc_identity()
    did = compute_termination_decision_id(
        project_id=_PROJ,
        binding_gen=_GEN1,
        acquisition_id=_ACQ,
        task_id=_TASK,
        attempt_id=_ATTEMPT,
        fencing_token=_FENCING,
        cause="cancel_request",
    )
    dec = TerminationDecision(
        decision_id=did,
        project_id=_PROJ,
        binding_gen=_GEN1,
        acquisition_id=_ACQ,
        task_id=_TASK,
        attempt_id=_ATTEMPT,
        fencing_token=_FENCING,
        cause="cancel_request",
        process_identity=pi,
        grace_seconds=5.0,
        state=TerminationState.PENDING,
        shared_commitment=SharedCommitmentState.PENDING,
        created_at=_T0,
        updated_at=_T0,
    )
    rec = _make_record(
        LocalResponsibilityState.TERMINATING,
        process_identity=pi,
        termination_decision_id=did,
    )
    plan = reconciliation.plan_attempt_reconciliation(
        rec,
        evidence=reconciliation.EvidenceBundle(terminations=(dec,)),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=reconciliation.SharedAttemptObservation(observed=True),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T0,
    )
    sync_actions = [a for a in plan.actions if isinstance(a, reconciliation.SubmitSharedSync)]
    assert len(sync_actions) == 1
    req = sync_actions[0].request
    assert isinstance(req, CommitTerminationSignalRequest)
    assert req.process_identity == pi

    with pytest.raises(ValidationError):
        CommitTerminationSignalRequest(
            project_id=_PROJ,
            task_id=_TASK,
            attempt_id=_ATTEMPT,
            acquisition_id=_ACQ,
            fencing_token=_FENCING,
            signal_kind="cancel_request",
            decision_id=req.decision_id,
            requested_at=_T0,
            process_identity=SimpleNamespace(),  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# S2-21: resolve_task_env strips ALL inherited QEXP_* variables
# ---------------------------------------------------------------------------


def test_s2_21_resolve_task_env_strips_all_inherited_qexp_vars() -> None:
    resolved = env.resolve_task_env(
        None,
        base_env={
            "PATH": "/usr/bin",
            "KEEP_ME": "yes",
            "QEXP_MACHINE_RUNTIME_ROOT": "/stale/machine",
            "QEXP_CUSTOM_STALE": "should-be-stripped",
            "QEXP_PROGRESS_TOKEN": "stale-token",
            "QEXP_TASK_ID": "stale-task",
            "QEXP_GUARDIAN_TARGET_FOO": "stale-guardian",
        },
        assigned_gpus=(),
        is_cpu_only=True,
        task_id=_TASK.value,
        group_name="grp-a",
        attempt_number=2,
        progress_env={"QEXP_PROGRESS_PATH": "/tmp/progress.json"},
    )
    assert resolved["KEEP_ME"] == "yes"
    assert "QEXP_MACHINE_RUNTIME_ROOT" not in resolved
    assert "QEXP_CUSTOM_STALE" not in resolved
    assert "QEXP_PROGRESS_TOKEN" not in resolved
    assert "QEXP_GUARDIAN_TARGET_FOO" not in resolved
    assert resolved["QEXP_TASK_ID"] == _TASK.value
    assert resolved["QEXP_GROUP_NAME"] == "grp-a"
    assert resolved["QEXP_ATTEMPT_NUMBER"] == "2"
    assert resolved["QEXP_PROGRESS_PATH"] == "/tmp/progress.json"


def test_runner_reap_process_group_orphans_targets_pgid_and_bounds_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from qqtools.plugins.qexp.execution import runner

    seen_calls: list[tuple[int, int]] = []
    sleeps: list[float] = []
    now_box = [100.0]

    def _fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now_box[0] += dt

    monkeypatch.setattr(runner.time, "monotonic", lambda: now_box[0])
    monkeypatch.setattr(runner.time, "sleep", _fake_sleep)

    # Case 1: immediate ECHILD -> zero sleeps, targets -pgid exclusively.
    def _immediate_echild(pid: int, opts: int) -> tuple[int, int]:
        seen_calls.append((pid, opts))
        raise ChildProcessError

    monkeypatch.setattr(runner.os, "waitpid", _immediate_echild)
    runner._reap_process_group_orphans(4321)
    assert seen_calls == [(-4321, os.WNOHANG)]
    assert sleeps == []

    # Case 2: reaps zombie, retries EINTR on waitpid and sleep, waits through teardown, stops on ECHILD.
    outcomes: list[tuple[int, int] | BaseException] = [
        InterruptedError(),
        (5001, 9),
        (0, 0),
        (0, 0),
        (5002, 9),
        ChildProcessError(),
    ]
    seen_calls.clear()
    sleep_raises = [True, False]

    def _flaky_sleep(dt: float) -> None:
        sleeps.append(dt)
        now_box[0] += dt
        if sleep_raises and sleep_raises.pop(0):
            raise InterruptedError

    def _step_waitpid(pid: int, opts: int) -> tuple[int, int]:
        seen_calls.append((pid, opts))
        nxt = outcomes.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    monkeypatch.setattr(runner.time, "sleep", _flaky_sleep)
    monkeypatch.setattr(runner.os, "waitpid", _step_waitpid)
    runner._reap_process_group_orphans(4321, timeout_s=0.5)
    assert len(seen_calls) == 6
    assert all(call == (-4321, os.WNOHANG) for call in seen_calls)
    assert len(sleeps) == 2

    # Case 3: surviving member never exits -> bounded return at timeout_s without hanging.
    sleeps.clear()
    monkeypatch.setattr(runner.time, "sleep", _fake_sleep)
    monkeypatch.setattr(runner.os, "waitpid", lambda _pid, _opts: (0, 0))
    runner._reap_process_group_orphans(4321, timeout_s=0.025)
    assert sleeps and sum(sleeps) == pytest.approx(0.025)

    # Case 4: continuous pid > 0 still respects deadline without looping forever.
    reap_ticks = [0]

    def _always_reaping(_pid: int, _opts: int) -> tuple[int, int]:
        reap_ticks[0] += 1
        now_box[0] += 0.01
        return (6000 + reap_ticks[0], 9)

    monkeypatch.setattr(runner.os, "waitpid", _always_reaping)
    runner._reap_process_group_orphans(4321, timeout_s=0.03)
    assert 1 <= reap_ticks[0] <= 4
