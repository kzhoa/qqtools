"""Regression tests for Astra High final audit findings (Track F2): C8, C9, C10, C11, C13, S3."""

from __future__ import annotations

import errno
import json
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.execution import evidence, guardian, runner
from qqtools.plugins.qexp.execution.evidence import LaunchIntentRecord, RegistrationRecord, read_exit, read_registration
from qqtools.plugins.qexp.execution.ports import CommitTerminalRequest
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult
from qqtools.plugins.qexp.execution.proofs import compute_termination_decision_id
from qqtools.plugins.qexp.execution.reconciliation import (
    EvidenceBundle,
    NoopWait,
    SharedAttemptObservation,
    SubmitResponsibilityTransition,
    SubmitSharedSync,
    plan_attempt_reconciliation,
)
from qqtools.plugins.qexp.execution.runner_port import ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed
from qqtools.plugins.qexp.execution.termination import (
    SharedCommitmentState,
    SignalAttemptRecord,
    TerminationDecision,
    TerminationState,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    ConsumeLaunchStatus,
    Digest,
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
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MarkLocalExited,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    config,
    identity,
    paths,
    registry,
    replacement,
)
from qqtools.plugins.qexp.machine.errors import RegistryError
from qqtools.plugins.qexp.storage.codec import canonical_json_digest

_T0 = "2026-12-21T10:00:00.000000Z"
_T1 = "2026-12-21T10:00:10.000000Z"
_RUNTIME_ID = RuntimeId("a" * 64)
_PROJECT_ID = ProjectId("proj-f2")
_BINDING_GEN = Incarnation("bind-gen-1")
_ACQ_ID = AcquisitionId("acq-f2-001")
_TASK_ID = TaskId.from_entropy(b"\x02" * 8)
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_FENCING = FencingToken(7)
_LAUNCH_ID = LaunchId("1" * 32)
_NONCE = Nonce("3" * 32)
_HOST_ID = HostId("host-f2-1")
_BOOT_ID = BootId("11111111-2222-4333-8444-555555555555")
_MACHINE = MachineName("node-f2")
_TX_ID = TxId("tx-f2-001")
_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)
_ABSENT = ProcessProbeResult(
    verdict=ProbeVerdict.ABSENT,
    reason=ReasonRef("execution", "process_absent"),
    exact_state="exited_absent",
)
_ALIVE = ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive")


def _claimant() -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_FENCING,
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE,
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=999,
    )


def _process_identity() -> ProcessIdentity:
    return ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=12345,
        wrapper_start_ticks=999,
        process_group_id=23456,
        process_group_start_ticks=1111,
    )


def _registration(pi: ProcessIdentity | None = None) -> RegistrationRecord:
    return RegistrationRecord(
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        acquisition_id=_ACQ_ID,
        fencing_token=_FENCING,
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE,
        machine_name=_MACHINE,
        process_identity=_process_identity() if pi is None else pi,
        assigned_gpus=(),
        is_cpu_only=True,
        command=("true",),
        working_directory="/tmp",
        process_created_at=_T0,
        created_at=_T0,
    )


def _intent() -> LaunchIntentRecord:
    return LaunchIntentRecord(
        claimant=_claimant(),
        task_id=_TASK_ID,
        attempt_number=1,
        assigned_gpus=(),
        is_cpu_only=True,
        command=("true",),
        working_directory="/tmp",
        consume_winner_proof={
            "cell_incarnation": "inc-1",
            "rev": 1,
            "tx_id": _TX_ID.value,
            "commit_nonce": "nonce-1",
        },
        created_at=_T0,
    )


def _make_record(
    state: LocalResponsibilityState,
    *,
    process_identity: ProcessIdentity | None = None,
    local_exit_proof: dict[str, Any] | None = None,
    termination_decision_id: str | None = None,
) -> LocalResponsibilityRecord:
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ_ID,
        rev=3,
        state=state,
        capacity_held=state is not LocalResponsibilityState.EXIT_AWAITING_SHARED,
        identity=ResponsibilityIdentity(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            shared_root="/tmp/shared-f2",
            binding_generation=_BINDING_GEN,
            task_id=_TASK_ID,
            group_name=None,
            machine_name=_MACHINE,
            attempt_id=_ATTEMPT_ID,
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
        send_gate=ResponsibilitySendGate(tx_id=_TX_ID),
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            process_identity=process_identity,
            process_created_at=_T0 if process_identity is not None else None,
            local_exited_at=_T1 if local_exit_proof is not None else None,
            local_exit_proof=local_exit_proof,
            termination_decision_id=termination_decision_id,
            termination_reason="shared_terminate_running" if termination_decision_id else None,
            termination_requested_at=_T1 if termination_decision_id else None,
        ),
        settlement=ResponsibilitySettlement(),
        cleanup_receipt=None,
        created_at=_T0,
        updated_at=_T1,
    )


# ---------------------------------------------------------------------------
# C8: guardian Popen() OSError persists immutable spawn-failure evidence
# ---------------------------------------------------------------------------


class _FakeLaunchGatePort:
    def __init__(self, payload: LaunchExecutionPayload) -> None:
        self._payload = payload

    def consume_launch(self, claimant: LaunchClaimant) -> ConsumeLaunchResult:
        return ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=self._payload,
            winner_proof={
                "cell_incarnation": "inc-1",
                "rev": 1,
                "tx_id": _TX_ID.value,
                "commit_nonce": "nonce-f2",
            },
        )

    def load_task_env(self, task_id: TaskId, submission_op_id: Any) -> Any:
        return None

    def prepare_progress_env(self, payload: LaunchExecutionPayload, *, wrapper_start_ticks: int) -> dict[str, str]:
        return {}


def test_c8_guardian_popen_oserror_persists_registration_and_exit_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine_root = tmp_path / "machine"
    shared_log = tmp_path / "task.log"
    workdir = tmp_path / "work"
    workdir.mkdir()
    seed = RunnerClaimantSeed(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        fencing_token=_FENCING,
        launch_id=_LAUNCH_ID,
    )
    payload = LaunchExecutionPayload(
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        acquisition_id=_ACQ_ID,
        fencing_token=_FENCING,
        launch_id=_LAUNCH_ID,
        machine_name=_MACHINE,
        group_name=None,
        command=("true",),
        working_directory=str(workdir),
        assigned_gpus=(),
        is_cpu_only=True,
        submission_op_id=None,
        shared_log_path=shared_log,
    )

    def _boom_popen(*args: Any, **kwargs: Any) -> Any:
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(runner.subprocess, "Popen", _boom_popen)

    with pytest.raises(OSError) as exc_info:
        runner.run_attempt(
            machine_root=machine_root,
            seed=seed,
            gate_port=_FakeLaunchGatePort(payload),
            runner_nonce=_NONCE,
            now_utc_fn=lambda: _T0,
        )
    assert exc_info.value.errno == errno.EAGAIN

    reg = read_registration(machine_root, _PROJECT_ID, _ATTEMPT_ID)
    ex = read_exit(machine_root, _PROJECT_ID, _ATTEMPT_ID)
    assert reg is None
    assert ex is None

    sf_path = evidence.attempt_evidence_dir(machine_root, _PROJECT_ID, _ATTEMPT_ID) / "launch_spawn_failed.json"
    assert sf_path.is_file()
    sf_data = json.loads(sf_path.read_text(encoding="utf-8"))
    assert sf_data["kind"] == "launch_spawn_failed"
    assert sf_data["observed_exit_code"] == 71
    assert sf_data["errno"] == errno.EAGAIN

    # Verify reconciliation closes directly from prelaunch LAUNCH_INTENT -> MarkLocalExited
    # without ever passing through MarkLive.
    prelaunch_rec = _make_record(LocalResponsibilityState.LAUNCH_INTENT, process_identity=None)
    plan = plan_attempt_reconciliation(
        prelaunch_rec,
        evidence=EvidenceBundle(intent=_intent(), registration=None, exit_record=None, spawn_failed=sf_data),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(observed=True, attempt_status="starting"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T1,
    )
    trs = [a.transition for a in plan.actions if isinstance(a, SubmitResponsibilityTransition)]
    assert len(trs) == 1
    assert isinstance(trs[0], MarkLocalExited)
    assert trs[0].exit_proof["spawn_failed"] is True
    assert trs[0].exit_proof["observed_exit_code"] == 71


# ---------------------------------------------------------------------------
# C9: runner death after registration with absent wrapper + pgid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state", [LocalResponsibilityState.LIVE, LocalResponsibilityState.TERMINATING])
def test_c9_abnormal_exit_recovers_when_both_identities_absent(state: LocalResponsibilityState) -> None:
    pi = _process_identity()
    reg = _registration(pi)
    did = None
    terminations: tuple[TerminationDecision, ...] = ()
    if state is LocalResponsibilityState.TERMINATING:
        did = compute_termination_decision_id(
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=_ACQ_ID,
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            fencing_token=_FENCING,
            cause="shared_terminate_running",
        )
        terminations = (
            TerminationDecision(
                decision_id=did,
                project_id=_PROJECT_ID,
                binding_gen=_BINDING_GEN,
                acquisition_id=_ACQ_ID,
                task_id=_TASK_ID,
                attempt_id=_ATTEMPT_ID,
                fencing_token=_FENCING,
                process_identity=pi,
                cause="shared_terminate_running",
                state=TerminationState.CONFIRMED,
                shared_commitment=SharedCommitmentState.COMMITTED,
                grace_seconds=5.0,
                created_at=_T1,
                updated_at=_T1,
                shared_committed_at=_T1,
                sigterm_sent_at=_T1,
                confirmed_at=_T1,
                signal_attempts=(SignalAttemptRecord(signal_name="SIGTERM", sent_at=_T1, outcome="delivered"),),
            ),
        )
    rec = _make_record(state, process_identity=pi, termination_decision_id=did)
    plan = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(
            intent=_intent(),
            registration=reg,
            exit_record=None,
            terminations=terminations,
            evidence_dir_readable=True,
            missing_files_proven_enoent=True,
        ),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(observed=True, attempt_status="running"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T1,
    )
    trs = [a.transition for a in plan.actions if isinstance(a, SubmitResponsibilityTransition)]
    assert len(trs) == 1
    assert isinstance(trs[0], MarkLocalExited)
    assert trs[0].exit_proof["abnormal_exit"] is True
    assert trs[0].exit_proof["exit_code_unknown"] is True


def test_c9_does_not_release_if_missing_not_proven_enoent_or_probe_alive() -> None:
    pi = _process_identity()
    reg = _registration(pi)
    rec = _make_record(LocalResponsibilityState.LIVE, process_identity=pi)

    plan_unproven = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(
            intent=_intent(),
            registration=reg,
            exit_record=None,
            evidence_dir_readable=True,
            missing_files_proven_enoent=False,
        ),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(observed=True, attempt_status="running"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T1,
    )
    assert all(isinstance(a, NoopWait) for a in plan_unproven.actions)

    plan_alive = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(
            intent=_intent(),
            registration=reg,
            exit_record=None,
            evidence_dir_readable=True,
            missing_files_proven_enoent=True,
        ),
        wrapper_probe=_ABSENT,
        pgid_probe=_ALIVE,
        shared_obs=SharedAttemptObservation(observed=True, attempt_status="running"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T1,
    )
    assert all(isinstance(a, NoopWait) for a in plan_alive.actions)


# ---------------------------------------------------------------------------
# C11: EXIT_AWAITING_SHARED recovers observed_exit_code from local_exit_proof
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("proof", "expected_status", "expected_code"),
    [
        ({"exit_digest": "a" * 64, "observed_exit_code": 0, "signal": None}, "succeeded", 0),
        ({"exit_digest": "a" * 64, "observed_exit_code": 2, "signal": None}, "failed", 2),
        (
            {
                "abnormal_exit": True,
                "exit_code_unknown": True,
                "registration_digest": "b" * 64,
                "reason_code": "r",
            },
            "failed",
            None,
        ),
    ],
)
def test_c11_exit_awaiting_shared_recovers_status_from_local_exit_proof(
    proof: dict[str, Any],
    expected_status: str,
    expected_code: int | None,
) -> None:
    rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        process_identity=_process_identity(),
        local_exit_proof=proof,
    )
    plan = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(registration=_registration(), exit_record=None),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(observed=True, attempt_status="running"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T1,
    )
    syncs = [a.request for a in plan.actions if isinstance(a, SubmitSharedSync)]
    assert len(syncs) == 1
    assert isinstance(syncs[0], CommitTerminalRequest)
    assert syncs[0].terminal_status == expected_status
    assert syncs[0].exit_code == expected_code


@pytest.mark.parametrize(
    "proof",
    [
        {"exit_digest": "a" * 64, "observed_exit_code": False, "signal": None},
        {"exit_digest": "a" * 64, "observed_exit_code": True, "signal": None},
        {"exit_digest": "not-a-valid-digest", "observed_exit_code": 0, "signal": None},
        {"abnormal_exit": True, "exit_code_unknown": True, "reason_code": "r"},
        {"abnormal_exit": True, "exit_code_unknown": True, "observed_exit_code": 0, "reason_code": "r"},
        {
            "abnormal_exit": True,
            "exit_code_unknown": True,
            "observed_exit_code": 0,
            "registration_digest": "b" * 64,
            "reason_code": "r",
        },
        {"exit_digest": "a" * 64, "signal": None},
    ],
)
def test_c11_exit_awaiting_shared_waits_when_proof_lacks_valid_exit_code(proof: dict[str, Any]) -> None:
    rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        process_identity=_process_identity(),
        local_exit_proof=proof,
    )
    plan = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(registration=_registration(), exit_record=None),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(observed=True, attempt_status="running"),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_T1,
    )
    assert all(isinstance(a, NoopWait) for a in plan.actions)
    assert plan.reason is not None and plan.reason.code == "incomplete_local_exit_proof"


# ---------------------------------------------------------------------------
# C13: identity replacement preserves log_max_bytes (and recovers from archive)
# ---------------------------------------------------------------------------


def test_c13_replacement_preserves_log_max_bytes_and_recovers_from_archive(tmp_path: Path) -> None:
    mpaths = paths.MachinePaths(tmp_path / "machine", allow_volatile_for_test=True)
    host_id = HostId(storage.read_host_machine_id())
    old_seed = "1" * 64
    rep_store = replacement.IdentityReplacementStore(mpaths)
    init_outcome = rep_store.replace_identity(
        machine_name=MachineName("box-f2"),
        agent_mode="daemon",
        loop_interval_s=2.0,
        seed=old_seed,
        transaction_id=kernel.OperationId("init-c13"),
    )
    old_rid = init_outcome.new_runtime_id
    cfg_store = config.MachineConfigStore(mpaths)
    custom_limit = 2 * 1024 * 1024
    current_cfg = cfg_store.load_readonly()
    assert current_cfg is not None
    cfg_store.save_config(
        config.AgentConfig(
            2,
            current_cfg.revision.next(),
            current_cfg.machine_name,
            current_cfg.agent_mode,
            current_cfg.loop_interval_s,
            _T0,
            log_max_bytes=custom_limit,
        ),
        expected_revision=kernel.ExpectedRevision(current_cfg.revision),
    )

    outcome = rep_store.replace_identity(seed="2" * 64)
    assert outcome.new_runtime_id != old_rid
    reloaded = cfg_store.load_readonly()
    assert reloaded is not None
    assert reloaded.log_max_bytes == custom_limit

    # Now simulate resuming an older staged transaction lacking log_max_bytes.
    tx_dict = replacement.ReplacementTransaction(
        schema_version=2,
        transaction_id=kernel.OperationId("replace-legacy-c13"),
        stage="staged",
        old_runtime_id=outcome.new_runtime_id,
        new_runtime_id=identity.compute_runtime_id("3" * 64, host_id),
        new_seed="3" * 64,
        host_id=host_id,
        machine_name=MachineName("box-f2"),
        agent_mode="daemon",
        loop_interval_s=2.0,
        archive_dir_name="legacy-c13-archive",
        started_at=_T0,
        updated_at=_T0,
    ).to_dict()
    assert "log_max_bytes" not in tx_dict
    mpaths.replacement_transaction_file.write_text(json.dumps(tx_dict), encoding="utf-8")

    resumed = rep_store.replace_identity()
    assert resumed.resumed is True
    reloaded_after_resume = cfg_store.load_readonly()
    assert reloaded_after_resume is not None
    assert reloaded_after_resume.log_max_bytes == custom_limit


# ---------------------------------------------------------------------------
# S3 (registry side): publication_stage classification in RegistryError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("atomic_stage", "expected_pub_stage"),
    [
        ("pre_replace", "pre_replace"),
        ("replace_unknown", "post_replace_uncertain"),
        ("post_replace", "post_replace_uncertain"),
    ],
)
def test_s3_registry_write_snapshot_classifies_atomic_replace_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    atomic_stage: str,
    expected_pub_stage: str,
) -> None:
    mpaths = paths.MachinePaths(tmp_path / "machine", allow_volatile_for_test=True)
    mpaths.root.mkdir(parents=True)
    store = registry.ProjectRegistry(mpaths)
    snap = registry.RegistrySnapshot(Revision(1), (), {})

    def _fail_replace(*args: Any, **kwargs: Any) -> None:
        raise storage.AtomicReplaceError(atomic_stage, OSError(errno.EIO, "disk io error"))  # type: ignore[arg-type]

    monkeypatch.setattr(registry, "atomic_replace_json", _fail_replace)

    with pytest.raises(RegistryError) as exc_info:
        store._write_snapshot(snap)
    assert exc_info.value.details.get("publication_stage") == expected_pub_stage


def test_s3_registry_write_snapshot_classifies_fsync_failure_as_uncertain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mpaths = paths.MachinePaths(tmp_path / "machine", allow_volatile_for_test=True)
    mpaths.root.mkdir(parents=True)
    store = registry.ProjectRegistry(mpaths)
    snap = registry.RegistrySnapshot(Revision(1), (), {})

    def _fail_fsync(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.EIO, "fsync failed")

    monkeypatch.setattr(registry, "fsync_directory", _fail_fsync)

    with pytest.raises(RegistryError) as exc_info:
        store._write_snapshot(snap)
    assert exc_info.value.details.get("publication_stage") == "post_replace_uncertain"


# ---------------------------------------------------------------------------
# C8 + C9 supervisor wiring: load launch_spawn_failed.json & re-read exit.json
# ---------------------------------------------------------------------------


def test_c8_supervisor_load_bundle_reads_spawn_failed_and_rejects_corrupt(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor

    ev_dir = evidence.attempt_evidence_dir(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    ev_dir.mkdir(parents=True)
    sf_payload = {
        "schema_version": 2,
        "kind": "launch_spawn_failed",
        "project_id": _PROJECT_ID.value,
        "task_id": _TASK_ID.value,
        "attempt_id": _ATTEMPT_ID.value,
        "attempt_number": 1,
        "acquisition_id": _ACQ_ID.value,
        "fencing_token": _FENCING.value,
        "launch_id": _LAUNCH_ID.value,
        "runner_nonce": _NONCE.value,
        "wrapper_pid": 12345,
        "wrapper_start_ticks": 999,
        "observed_exit_code": 71,
        "errno": errno.EAGAIN,
        "error_message": "Resource temporarily unavailable",
        "created_at": _T0,
    }
    sf_path = ev_dir / "launch_spawn_failed.json"
    sf_path.write_text(json.dumps(sf_payload), encoding="utf-8")

    sup = AttemptSupervisor.__new__(AttemptSupervisor)
    sup._root = tmp_path
    sup._storage = storage.DurableStore()

    bundle = sup._load_bundle(_PROJECT_ID, _ATTEMPT_ID)
    assert bundle.evidence_dir_readable is True
    assert bundle.spawn_failed is not None
    assert bundle.spawn_failed["kind"] == "launch_spawn_failed"
    assert bundle.spawn_failed["observed_exit_code"] == 71

    sf_path.write_text("{not-json", encoding="utf-8")
    bad_bundle = sup._load_bundle(_PROJECT_ID, _ATTEMPT_ID)
    assert bad_bundle.evidence_dir_readable is False
    assert bad_bundle.missing_files_proven_enoent is False


def test_c9_supervisor_reconcile_one_rereads_exit_after_absent_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    from qqtools.plugins.qexp.execution import reconciliation
    from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor

    pi = _process_identity()
    reg = _registration(pi)
    ex = evidence.ExitRecord(
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        acquisition_id=_ACQ_ID,
        fencing_token=_FENCING,
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE,
        process_identity=pi,
        observed_exit_code=0,
        signal=None,
        observed_at=_T1,
    )
    rec = _make_record(LocalResponsibilityState.LIVE, process_identity=pi)

    calls = {"load": 0, "seen_exit": False}

    def _fake_load_bundle(p: ProjectId, a: AttemptId) -> EvidenceBundle:
        calls["load"] += 1
        if calls["load"] == 1:
            return EvidenceBundle(intent=_intent(), registration=reg, exit_record=None)
        return EvidenceBundle(intent=_intent(), registration=reg, exit_record=ex)

    def _fake_plan(*args: Any, **kwargs: Any) -> Any:
        calls["seen_exit"] = kwargs["evidence"].exit_record is ex
        return reconciliation.ReconcilePlan(
            acquisition_id=rec.acquisition_id,
            state=rec.state,
            actions=(reconciliation.NoopWait(ReasonRef("execution", "ok"), "ok"),),
            reason=ReasonRef("execution", "ok"),
        )

    class _DummyCleanup:
        def _scope_fn(self) -> None:
            return None

    sup = AttemptSupervisor.__new__(AttemptSupervisor)
    sup._is_claim_active = None
    sup._reconcile_backoff = {}
    sup._capabilities = _LIVE_CAPS
    sup._handoff_timeout_s = 30.0
    sup._live_obs_ttl_s = 5.0
    sup._cleanup = _DummyCleanup()
    sup._now_fn = lambda: _T1
    sup._mono_fn = lambda: 100.0
    sup._lookup_obs = lambda r: (SharedAttemptObservation(observed=True, attempt_status="running"), 100.0)
    sup._load_bundle = _fake_load_bundle
    sup._probe_record = lambda r, b, o: (_ABSENT, _ABSENT)
    sup._handoff_active = lambda acq: False
    sup._execute_actions = lambda r, a, emit_shared, allow_local: (0, 0, 0, 0)

    monkeypatch.setattr(reconciliation, "plan_attempt_reconciliation", _fake_plan)

    sup._reconcile_one(rec, emit_shared=False, allow_local=True)
    assert calls["load"] == 2
    assert calls["seen_exit"] is True


def test_c8_supervisor_reconcile_one_rereads_spawn_failed_after_wrapper_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qqtools.plugins.qexp.execution import reconciliation
    from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor

    rec = _make_record(LocalResponsibilityState.LAUNCH_INTENT, process_identity=None)
    sf = {
        "schema_version": 2,
        "kind": "launch_spawn_failed",
        "project_id": _PROJECT_ID.value,
        "task_id": _TASK_ID.value,
        "attempt_id": _ATTEMPT_ID.value,
        "attempt_number": 1,
        "acquisition_id": _ACQ_ID.value,
        "fencing_token": _FENCING.value,
        "launch_id": _LAUNCH_ID.value,
        "runner_nonce": _NONCE.value,
        "wrapper_pid": 12345,
        "wrapper_start_ticks": 999,
        "observed_exit_code": 71,
        "errno": errno.EAGAIN,
        "error_message": "Resource temporarily unavailable",
        "created_at": _T0,
    }
    calls = {"load": 0, "seen_spawn_failed": False}

    def _fake_load_bundle(p: ProjectId, a: AttemptId) -> EvidenceBundle:
        calls["load"] += 1
        if calls["load"] == 1:
            return EvidenceBundle(intent=_intent(), registration=None, spawn_failed=None)
        return EvidenceBundle(intent=_intent(), registration=None, spawn_failed=sf)

    def _fake_plan(*args: Any, **kwargs: Any) -> Any:
        calls["seen_spawn_failed"] = kwargs["evidence"].spawn_failed is not None
        return reconciliation.ReconcilePlan(
            acquisition_id=rec.acquisition_id,
            state=rec.state,
            actions=(reconciliation.NoopWait(ReasonRef("execution", "ok"), "ok"),),
            reason=ReasonRef("execution", "ok"),
        )

    class _DummyCleanup:
        def _scope_fn(self) -> None:
            return None

    sup = AttemptSupervisor.__new__(AttemptSupervisor)
    sup._is_claim_active = None
    sup._reconcile_backoff = {}
    sup._capabilities = _LIVE_CAPS
    sup._handoff_timeout_s = 30.0
    sup._live_obs_ttl_s = 5.0
    sup._cleanup = _DummyCleanup()
    sup._now_fn = lambda: _T1
    sup._mono_fn = lambda: 100.0
    sup._lookup_obs = lambda r: (SharedAttemptObservation(observed=True, attempt_status="starting"), 100.0)
    sup._load_bundle = _fake_load_bundle
    sup._probe_record = lambda r, b, o: (_ABSENT, None)
    sup._handoff_active = lambda acq: False
    sup._execute_actions = lambda r, a, emit_shared, allow_local: (0, 0, 0, 0)

    monkeypatch.setattr(reconciliation, "plan_attempt_reconciliation", _fake_plan)

    sup._reconcile_one(rec, emit_shared=False, allow_local=True)
    assert calls["load"] == 2
    assert calls["seen_spawn_failed"] is True


def test_c10_list_surviving_pgid_members_handles_proc_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeEntry:
        def __init__(self, name: str) -> None:
            self.name = name

    class _BoomIter:
        def __enter__(self) -> _BoomIter:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def __iter__(self) -> _BoomIter:
            return self

        def __next__(self) -> _FakeEntry:
            raise OSError(errno.EIO, "proc read error")

    monkeypatch.setattr(guardian.os, "scandir", lambda path: _BoomIter())
    assert guardian._list_surviving_pgid_members(99999, 1) is None

    class _Entries:
        def __init__(self, names: list[str]) -> None:
            self._entries = [_FakeEntry(n) for n in names]

        def __enter__(self) -> _Entries:
            return self

        def __iter__(self) -> Any:
            return iter(self._entries)

        def __exit__(self, *args: object) -> None:
            return None

    # Vanished PID (FileNotFoundError -> None) is treated as exited -> empty group.
    monkeypatch.setattr(guardian.os, "scandir", lambda path: _Entries(["4242"]))
    monkeypatch.setattr(guardian, "_read_proc_stat_entry", lambda pid: None)
    assert guardian._list_surviving_pgid_members(99999, 1) == []

    # Unreadable PID stat (PermissionError -> "unreadable") returns None instead of empty.
    monkeypatch.setattr(guardian.os, "scandir", lambda path: _Entries(["4242"]))
    monkeypatch.setattr(guardian, "_read_proc_stat_entry", lambda pid: "unreadable")
    assert guardian._list_surviving_pgid_members(99999, 1) is None

    # Verify _read_proc_stat_entry itself distinguishes FileNotFoundError vs PermissionError.
    monkeypatch.undo()
    orig_read_text = Path.read_text

    def _raise_fnf(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == Path("/proc/999999/stat"):
            raise FileNotFoundError("gone")
        if self == Path("/proc/888888/stat"):
            raise PermissionError(errno.EACCES, "denied")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _raise_fnf)
    assert guardian._read_proc_stat_entry(999999) is None
    assert guardian._read_proc_stat_entry(888888) == "unreadable"
