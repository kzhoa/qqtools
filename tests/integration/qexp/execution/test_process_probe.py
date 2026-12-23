"""Integration tests for ``qexp_v2.execution`` runner leaf contracts and process probing.

Uses real Linux subprocesses and process groups (``start_new_session=True``) without
``setuptools`` or ``rich``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qqtools.plugins.qexp import execution
from qqtools.plugins.qexp.execution import errors as exec_errors
from qqtools.plugins.qexp.execution import process_probe, runner_port
from qqtools.plugins.qexp.execution.errors import (
    EXECUTION_REASON_NAMESPACE,
    AlreadyClaimedByOtherError,
    EvidenceCorruptError,
    ExecutionError,
    ExecutionReasonCode,
    LaunchGateError,
    TaskEnvResolutionError,
)
from qqtools.plugins.qexp.execution.process_probe import (
    ProbeVerdict,
    ProcessProbeResult,
    current_process_identity_parts,
    probe_claimant_process,
    probe_process_group,
    probe_wrapper_process,
)
from qqtools.plugins.qexp.execution.runner_port import ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityDomain,
    BootId,
    ConsumeLaunchStatus,
    FencingToken,
    HostId,
    Incarnation,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RuntimeId,
    TaskId,
    ValidationError,
)
from qqtools.plugins.qexp.storage.os_env import ExactProcessStatus, ProcessPresence, observe_process_identity

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_ALT_BOOT_ID = "00000000-0000-4000-8000-000000000001"
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)


def _wait_for(predicate, *, timeout_s: float = 5.0, interval_s: float = 0.02) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval_s)
    raise AssertionError(f"condition did not become true within {timeout_s}s")


def _wait_for_stat(pid: int, *, timeout_s: float = 5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        obs = observe_process_identity(pid)
        if obs.state == "present" and obs.stat is not None:
            return obs.stat
        time.sleep(0.01)
    raise AssertionError(f"/proc/{pid}/stat did not become readable within {timeout_s}s")


def _read_pid_file(path: Path, *, timeout_s: float = 5.0) -> int:
    _wait_for(lambda: path.is_file() and path.read_text(encoding="utf-8").strip().isdigit(), timeout_s=timeout_s)
    return int(path.read_text(encoding="utf-8").strip())


def _make_claimant(
    *,
    host_id: HostId,
    boot_id: BootId,
    pid_ns: int,
    pid: int,
    start_ticks: int,
) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=RuntimeId("a" * 64),
        project_id=ProjectId("proj-alpha"),
        binding_gen=Incarnation("inc-1"),
        acquisition_id=AcquisitionId("acq-1"),
        attempt_id=_ATTEMPT_ID,
        fencing_token=FencingToken(1),
        launch_id=LaunchId("b" * 32),
        runner_nonce=Nonce("c" * 32),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=pid,
        wrapper_start_ticks=start_ticks,
    )


def _make_payload(tmp_path: Path) -> LaunchExecutionPayload:
    return LaunchExecutionPayload(
        project_id=ProjectId("proj-alpha"),
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        acquisition_id=AcquisitionId("acq-1"),
        fencing_token=FencingToken(1),
        launch_id=LaunchId("b" * 32),
        machine_name=MachineName("gpu-box-1"),
        group_name=None,
        command=(sys.executable, "-c", "pass"),
        working_directory=str(tmp_path),
        assigned_gpus=(0,),
        is_cpu_only=False,
        submission_op_id=OperationId("op-sub-1"),
        shared_log_path=tmp_path / "run.log",
    )


def _kill_group_safely(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def test_errors_and_reason_refs_contract() -> None:
    assert EXECUTION_REASON_NAMESPACE == "execution"
    seen_codes: set[str] = set()
    for member in ExecutionReasonCode:
        ref = member.to_ref()
        assert ref == ReasonRef("execution", member.value)
        assert ref.qualified == f"execution:{member.value}"
        seen_codes.add(member.value)
    assert len(seen_codes) == 17

    err = AlreadyClaimedByOtherError()
    assert isinstance(err, LaunchGateError)
    assert isinstance(err, ExecutionError)
    assert err.domain is AuthorityDomain.EXECUTION
    assert err.reason == ExecutionReasonCode.ALREADY_CLAIMED_BY_OTHER.to_ref()

    ev_err = EvidenceCorruptError()
    assert isinstance(ev_err, ExecutionError)
    assert ev_err.reason == ExecutionReasonCode.EVIDENCE_CORRUPT.to_ref()

    env_err = TaskEnvResolutionError()
    assert isinstance(env_err, ExecutionError)
    assert env_err.reason == ExecutionReasonCode.TASK_ENV_INVALID.to_ref()


def test_lazy_facade_exports_and_runner_port_invariants(tmp_path: Path) -> None:
    assert execution.ExecutionReasonCode is exec_errors.ExecutionReasonCode
    assert execution.ProbeVerdict is process_probe.ProbeVerdict
    assert execution.RunnerLaunchGatePort is runner_port.RunnerLaunchGatePort
    assert "ProbeVerdict" in dir(execution)
    with pytest.raises(AttributeError):
        _ = execution.nonexistent_symbol_xyz

    host_id, boot_id, pid_ns, pid, start_ticks = current_process_identity_parts()
    claimant = _make_claimant(host_id=host_id, boot_id=boot_id, pid_ns=pid_ns, pid=pid, start_ticks=start_ticks)
    payload = _make_payload(tmp_path)

    seed = RunnerClaimantSeed(
        runtime_id=RuntimeId("a" * 64),
        project_id=ProjectId("proj-alpha"),
        binding_gen=Incarnation("inc-1"),
        acquisition_id=AcquisitionId("acq-1"),
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        fencing_token=FencingToken(1),
        launch_id=LaunchId("b" * 32),
    )
    assert seed.attempt_id == _ATTEMPT_ID

    with pytest.raises(ValidationError):
        RunnerClaimantSeed(
            runtime_id=RuntimeId("a" * 64),
            project_id=ProjectId("proj-alpha"),
            binding_gen=Incarnation("inc-1"),
            acquisition_id=AcquisitionId("acq-1"),
            task_id=_TASK_ID,
            attempt_id=AttemptId(_TASK_ID, 2),
            attempt_number=1,
            fencing_token=FencingToken(1),
            launch_id=LaunchId("b" * 32),
        )

    proof_input = {"tx_id": "tx-1", "rev": 3}
    granted = ConsumeLaunchResult(
        status=ConsumeLaunchStatus.FIRST_GRANTED,
        claimant=claimant,
        payload=payload,
        winner_proof=proof_input,
    )
    proof_input["tx_id"] = "mutated"
    assert granted.winner_proof is not None and granted.winner_proof["tx_id"] == "tx-1"
    with pytest.raises(TypeError):
        granted.winner_proof["tx_id"] = "nope"  # type: ignore[index]

    with pytest.raises(ValidationError):
        ConsumeLaunchResult(status=ConsumeLaunchStatus.FIRST_GRANTED, claimant=claimant)

    with pytest.raises(ValidationError):
        ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof={"tx_id": "tx-1"},
            reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
        )

    already = ConsumeLaunchResult(status=ConsumeLaunchStatus.ALREADY_CONSUMED, claimant=claimant)
    assert already.claimant == claimant

    revoked = ConsumeLaunchResult(
        status=ConsumeLaunchStatus.REVOKED,
        revocation_proof={"release_due": True},
        reason=ExecutionReasonCode.LAUNCH_ABORTED.to_ref(),
    )
    assert revoked.revocation_proof is not None and revoked.revocation_proof["release_due"] is True
    with pytest.raises(ValidationError):
        ConsumeLaunchResult(status=ConsumeLaunchStatus.REVOKED)

    unknown = ConsumeLaunchResult(
        status=ConsumeLaunchStatus.UNKNOWN,
        reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
    )
    assert unknown.status is ConsumeLaunchStatus.UNKNOWN


def test_probe_wrapper_alive_zombie_exited_and_scope_checks() -> None:
    host_id, boot_id, pid_ns, self_pid, self_ticks = current_process_identity_parts()
    self_res = probe_wrapper_process(
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=self_pid,
        start_ticks=self_ticks,
    )
    assert self_res.verdict is ProbeVerdict.ALIVE
    assert self_res.reason is None
    assert self_res.exact_state == "alive"

    # Wrong host_id -> UNKNOWN(host_mismatch)
    host_res = probe_wrapper_process(
        host_id=HostId("foreign-host-xyz"),
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=self_pid,
        start_ticks=self_ticks,
    )
    assert host_res.verdict is ProbeVerdict.UNKNOWN
    assert host_res.reason == ExecutionReasonCode.HOST_MISMATCH.to_ref()

    # Wrong pid_ns -> UNKNOWN(pid_ns_mismatch)
    ns_res = probe_wrapper_process(
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns + 1,
        pid=self_pid,
        start_ticks=self_ticks,
    )
    assert ns_res.verdict is ProbeVerdict.UNKNOWN
    assert ns_res.reason == ExecutionReasonCode.PID_NS_MISMATCH.to_ref()

    # Wrong boot_id on same host -> ABSENT(rebooted_same_host)
    alt_boot = BootId(_ALT_BOOT_ID if boot_id.value != _ALT_BOOT_ID else "00000000-0000-4000-8000-000000000002")
    boot_res = probe_wrapper_process(
        host_id=host_id,
        boot_id=alt_boot,
        pid_ns=pid_ns,
        pid=self_pid,
        start_ticks=self_ticks,
    )
    assert boot_res.verdict is ProbeVerdict.ABSENT
    assert boot_res.reason == ExecutionReasonCode.REBOOTED_SAME_HOST.to_ref()

    # Wrong start_ticks -> ABSENT(process_reused)
    reused_res = probe_wrapper_process(
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        pid=self_pid,
        start_ticks=self_ticks + 12345,
    )
    assert reused_res.verdict is ProbeVerdict.ABSENT
    assert reused_res.reason == ExecutionReasonCode.PROCESS_REUSED.to_ref()

    # Real subprocess: alive -> zombie -> exited absent
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        stat = _wait_for_stat(proc.pid)
        claimant = _make_claimant(
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns,
            pid=proc.pid,
            start_ticks=stat.start_time_ticks,
        )
        assert probe_claimant_process(claimant).verdict is ProbeVerdict.ALIVE

        # Terminate without reaping yet -> kernel zombie state -> ABSENT(process_zombie)
        proc.kill()
        _wait_for(
            lambda: (
                (obs := observe_process_identity(proc.pid)).state == "present"
                and obs.stat is not None
                and obs.stat.state_char in {"Z", "X", "x"}
            )
        )
        zombie_res = probe_claimant_process(claimant)
        assert zombie_res.verdict is ProbeVerdict.ABSENT
        assert zombie_res.reason == ExecutionReasonCode.PROCESS_ZOMBIE.to_ref()
    finally:
        proc.kill()
        proc.wait(timeout=5)

    absent_res = probe_claimant_process(claimant)
    assert absent_res.verdict is ProbeVerdict.ABSENT
    assert absent_res.reason == ExecutionReasonCode.PROCESS_ABSENT.to_ref()


def test_probe_process_group_alive_exited_scope_and_wrong_ticks() -> None:
    host_id, boot_id, pid_ns, _, _ = current_process_identity_parts()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        start_new_session=True,
    )
    try:
        stat = _wait_for_stat(proc.pid)
        assert stat.pgrp == proc.pid
        identity = ProcessIdentity(
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns,
            wrapper_pid=proc.pid,
            wrapper_start_ticks=stat.start_time_ticks,
            process_group_id=proc.pid,
            process_group_start_ticks=stat.start_time_ticks,
        )

        alive_res = probe_process_group(identity)
        assert alive_res.verdict is ProbeVerdict.ALIVE
        assert alive_res.reason is None

        # Wrong host_id -> UNKNOWN(host_mismatch)
        bad_host = ProcessIdentity(
            host_id=HostId("other-host-1"),
            boot_id=boot_id,
            pid_ns=pid_ns,
            wrapper_pid=proc.pid,
            wrapper_start_ticks=stat.start_time_ticks,
            process_group_id=proc.pid,
            process_group_start_ticks=stat.start_time_ticks,
        )
        assert probe_process_group(bad_host).reason == ExecutionReasonCode.HOST_MISMATCH.to_ref()
        assert probe_process_group(bad_host).verdict is ProbeVerdict.UNKNOWN

        # Wrong pid_ns -> UNKNOWN(pid_ns_mismatch)
        bad_ns = ProcessIdentity(
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns + 7,
            wrapper_pid=proc.pid,
            wrapper_start_ticks=stat.start_time_ticks,
            process_group_id=proc.pid,
            process_group_start_ticks=stat.start_time_ticks,
        )
        assert probe_process_group(bad_ns).reason == ExecutionReasonCode.PID_NS_MISMATCH.to_ref()
        assert probe_process_group(bad_ns).verdict is ProbeVerdict.UNKNOWN

        # Wrong boot_id on same host -> ABSENT(rebooted_same_host)
        alt_boot = BootId(_ALT_BOOT_ID if boot_id.value != _ALT_BOOT_ID else "00000000-0000-4000-8000-000000000002")
        bad_boot = ProcessIdentity(
            host_id=host_id,
            boot_id=alt_boot,
            pid_ns=pid_ns,
            wrapper_pid=proc.pid,
            wrapper_start_ticks=stat.start_time_ticks,
            process_group_id=proc.pid,
            process_group_start_ticks=stat.start_time_ticks,
        )
        assert probe_process_group(bad_boot).verdict is ProbeVerdict.ABSENT
        assert probe_process_group(bad_boot).reason == ExecutionReasonCode.REBOOTED_SAME_HOST.to_ref()

        # Mismatched start_ticks while PGID is live -> UNKNOWN(identity_mismatch), never ABSENT
        wrong_ticks = ProcessIdentity(
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns,
            wrapper_pid=proc.pid,
            wrapper_start_ticks=stat.start_time_ticks + 9999,
            process_group_id=proc.pid,
            process_group_start_ticks=stat.start_time_ticks + 9999,
        )
        mismatch_res = probe_process_group(wrong_ticks)
        assert mismatch_res.verdict is ProbeVerdict.UNKNOWN
        assert mismatch_res.reason == ExecutionReasonCode.IDENTITY_MISMATCH.to_ref()
    finally:
        _kill_group_safely(proc.pid)
        proc.wait(timeout=5)

    exited_res = probe_process_group(identity)
    assert exited_res.verdict is ProbeVerdict.ABSENT
    assert exited_res.reason == ExecutionReasonCode.PROCESS_ABSENT.to_ref()


def test_probe_process_group_leader_exited_while_grandchild_alive(tmp_path: Path) -> None:
    host_id, boot_id, pid_ns, _, _ = current_process_identity_parts()
    leader_pid_file = tmp_path / "leader.pid"
    grandchild_pid_file = tmp_path / "grandchild.pid"

    # Spawn a session leader that spawns a grandchild in the same pgrp and then exits immediately.
    spawner_code = """
import os, pathlib, subprocess, sys
leader_file, gc_file = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
gc_file.write_text(str(gc.pid), encoding="utf-8")
leader_file.write_text(str(os.getpid()), encoding="utf-8")
"""
    leader = subprocess.Popen(
        [sys.executable, "-c", spawner_code, str(leader_pid_file), str(grandchild_pid_file)],
        start_new_session=True,
    )
    grandchild_pid: int | None = None
    try:
        leader_pid = _read_pid_file(leader_pid_file)
        assert leader_pid == leader.pid
        grandchild_pid = _read_pid_file(grandchild_pid_file)
        leader_stat = _wait_for_stat(leader.pid)
        identity = ProcessIdentity(
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns,
            wrapper_pid=leader.pid,
            wrapper_start_ticks=leader_stat.start_time_ticks,
            process_group_id=leader.pid,
            process_group_start_ticks=leader_stat.start_time_ticks,
        )

        # Case 1: leader is zombie (not yet reaped) while grandchild is alive in the same pgrp -> ALIVE.
        _wait_for(
            lambda: (
                (obs := observe_process_identity(leader.pid)).state == "present"
                and obs.stat is not None
                and obs.stat.state_char in {"Z", "X", "x"}
            )
        )
        zombie_leader_res = probe_process_group(identity)
        assert zombie_leader_res.verdict is ProbeVerdict.ALIVE

        # Case 2: leader is reaped while grandchild is still alive in the same pgrp -> UNKNOWN(leader_reaped_members_alive).
        leader.wait(timeout=5)
        reaped_res = probe_process_group(identity)
        assert reaped_res.verdict is ProbeVerdict.UNKNOWN
        assert reaped_res.reason == ExecutionReasonCode.LEADER_REAPED_MEMBERS_ALIVE.to_ref()
    finally:
        _kill_group_safely(leader.pid)
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if leader.poll() is None:
            leader.wait(timeout=5)
        if grandchild_pid is not None:
            _wait_for(lambda: observe_process_identity(grandchild_pid).state == "absent")

    assert probe_process_group(identity).verdict is ProbeVerdict.ABSENT


def test_probe_process_group_reused_with_esrch_and_unreadable_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    host_id, boot_id, pid_ns, self_pid, self_ticks = current_process_identity_parts()
    identity = ProcessIdentity(
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=self_pid,
        wrapper_start_ticks=self_ticks,
        process_group_id=self_pid,
        process_group_start_ticks=self_ticks,
    )

    monkeypatch.setattr(
        process_probe,
        "observe_exact_process_group",
        lambda *args, **kwargs: ExactProcessStatus(state="exited_reused", reason="start_time_ticks_mismatch"),
    )
    monkeypatch.setattr(
        process_probe,
        "observe_process_group_presence",
        lambda pgid: ProcessPresence(state="absent"),
    )
    esrch_res = probe_process_group(identity)
    assert esrch_res.verdict is ProbeVerdict.ABSENT
    assert esrch_res.reason == ExecutionReasonCode.PROCESS_REUSED.to_ref()

    monkeypatch.setattr(
        process_probe,
        "observe_process_group_presence",
        lambda pgid: ProcessPresence(state="present"),
    )
    present_reused = probe_process_group(identity)
    assert present_reused.verdict is ProbeVerdict.UNKNOWN
    assert present_reused.reason == ExecutionReasonCode.IDENTITY_MISMATCH.to_ref()

    monkeypatch.setattr(
        process_probe,
        "observe_exact_process_group",
        lambda *args, **kwargs: ExactProcessStatus(state="exited_zombie", reason="only_zombie_group_members"),
    )
    only_zombies = probe_process_group(identity)
    assert only_zombies.verdict is ProbeVerdict.UNKNOWN
    assert only_zombies.reason == ExecutionReasonCode.LEADER_REAPED_MEMBERS_ALIVE.to_ref()

    for detail, expected_code in (
        ("host_id_probe_failed:perm", ExecutionReasonCode.HOST_UNREADABLE),
        ("pid_ns_probe_failed:perm", ExecutionReasonCode.PID_NS_UNREADABLE),
        ("boot_id_probe_failed:perm", ExecutionReasonCode.BOOT_ID_UNREADABLE),
    ):
        monkeypatch.setattr(
            process_probe,
            "observe_exact_process",
            lambda *args, _d=detail, **kwargs: ExactProcessStatus(state="unknown", reason=_d),
        )
        res = probe_wrapper_process(
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns,
            pid=self_pid,
            start_ticks=self_ticks,
        )
        assert res.verdict is ProbeVerdict.UNKNOWN
        assert res.reason == expected_code.to_ref()

    with pytest.raises(ValidationError):
        ProcessProbeResult(
            verdict=ProbeVerdict.ALIVE,
            reason=ExecutionReasonCode.PROBE_UNKNOWN.to_ref(),
            exact_state="alive",
        )
    with pytest.raises(ValidationError):
        ProcessProbeResult(verdict=ProbeVerdict.UNKNOWN, reason=None, exact_state="unknown")


def test_fresh_python_I_runner_leaves_load_zero_machine_modules() -> None:
    script = """
import sys
sys.path.insert(0, sys.argv[1])

import qqtools.plugins.qexp.execution as execution
eager_submodules = sorted(
    name for name in sys.modules if name.startswith("qqtools.plugins.qexp.execution.")
)
assert eager_submodules == [], f"execution.__init__ eagerly imported: {eager_submodules}"

import qqtools.plugins.qexp.execution.process_probe
import qqtools.plugins.qexp.execution.runner_port

forbidden = sorted(
    name
    for name in sys.modules
    if any(
        name == f"qqtools.plugins.qexp.{sub}" or name.startswith(f"qqtools.plugins.qexp.{sub}.")
        for sub in ("machine", "project", "isolation", "projections", "agent", "app")
    )
    or name == "qqtools.plugins.qexp_v2"
    or name.startswith("qqtools.plugins.qexp_v2.")
)
assert forbidden == [], f"forbidden modules loaded: {forbidden}"
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(SRC_ROOT)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
