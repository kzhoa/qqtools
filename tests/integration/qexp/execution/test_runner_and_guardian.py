"""Integration tests for ``qexp_v2.execution.{guardian, runner}`` and lazy facade.

Exercises real subprocess chains (``runner -> guardian -> child/grandchild``),
``PR_SET_PDEATHSIG(SIGUSR1)`` binding strictly to ``runner`` PID (NOT Agent PID),
zero-nested-lock ``consume_launch`` assertions, launch-gate terminal outcomes,
fail-closed ``EX_CONFIG(78)`` handling, and fresh ``python -I`` import isolation
(without ``setuptools`` or ``rich``).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution.errors import ExecutionError, ExecutionReasonCode
from qqtools.plugins.qexp.execution.evidence import (
    EVIDENCE_SCHEMA_VERSION,
    LaunchAbortedRecord,
    read_exit,
    read_intent_pending,
    read_launch_aborted,
    read_launch_intent,
    read_registration,
)
from qqtools.plugins.qexp.execution.guardian import EX_CONFIG, run_guardian, run_guardian_fail_closed
from qqtools.plugins.qexp.execution.launch_gate import claim_intent_pending, seal_launch_aborted
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, probe_process_group, probe_wrapper_process
from qqtools.plugins.qexp.execution.runner import RunnerRunOutcome, run_attempt
from qqtools.plugins.qexp.execution.runner_port import ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    ConsumeLaunchStatus,
    FencingToken,
    Incarnation,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    ProjectId,
    ReasonRef,
    RuntimeId,
    TaskId,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_digest
from qqtools.plugins.qexp.storage.errors import (
    IoBoundaryViolationError,
    LockOrderViolationError,
    MutationFenceError,
    ReadOnlyViolationError,
    StrictJsonError,
)
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty
from qqtools.plugins.qexp.storage.os_env import observe_process_identity
from qqtools.plugins.qexp.storage.store import read_json_limited

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_PROJECT_ID = ProjectId("proj-alpha")
_TASK_ID = TaskId("0123456789ab")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_ACQ_ID = AcquisitionId("acq-1")
_LAUNCH_ID = LaunchId("b" * 32)
_NONCE_1 = Nonce("c" * 32)
_NONCE_2 = Nonce("d" * 32)
_RUNTIME_A = RuntimeId("a" * 64)
_INSTANCE_ID = InstanceId("f" * 32)
_OP_ID = OperationId("op-sub-1")
_MACHINE_NAME = MachineName("gpu-node-1")
_TIMESTAMP = "2026-12-21T00:00:00.000000Z"


def _make_seed() -> RunnerClaimantSeed:
    return RunnerClaimantSeed(
        runtime_id=_RUNTIME_A,
        project_id=_PROJECT_ID,
        binding_gen=Incarnation("inc-1"),
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
    )


def _make_payload(
    tmp_path: Path,
    *,
    command: tuple[str, ...],
    assigned_gpus: tuple[int, ...] = (0, 2),
    is_cpu_only: bool = False,
    submission_op_id: OperationId | None = _OP_ID,
) -> LaunchExecutionPayload:
    return LaunchExecutionPayload(
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        acquisition_id=_ACQ_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        machine_name=_MACHINE_NAME,
        group_name=None,
        command=command,
        working_directory=str(tmp_path),
        assigned_gpus=assigned_gpus,
        is_cpu_only=is_cpu_only,
        submission_op_id=submission_op_id,
        shared_log_path=tmp_path / "logs" / "attempt.log",
    )


def _make_task_env_doc(
    *,
    explicit_env: dict[str, str] | None = None,
    captured_present: dict[str, str] | None = None,
    inherit_mode: str = "auto",
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": 2,
        "submitting_runtime_id": _RUNTIME_A.value,
        "captured_present": {} if captured_present is None else captured_present,
        "captured_unset": [],
        "tasks": [
            {
                "task_id": _TASK_ID.value,
                "inherit_mode": inherit_mode,
                "explicit_env": {} if explicit_env is None else explicit_env,
            }
        ],
    }
    return {**body, "env_digest": canonical_json_digest(body)}


def _test_guardian_builder(
    command: Sequence[str],
    expected_runner_pid: int,
    fail_closed_reason: str | None,
) -> Sequence[str]:
    if fail_closed_reason is not None:
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from qqtools.plugins.qexp.execution.guardian import run_guardian_fail_closed; "
            "raise SystemExit(run_guardian_fail_closed(sys.argv[2], expected_runner_pid=int(sys.argv[3])))"
        )
        return (sys.executable, "-I", "-c", code, str(SRC_ROOT), fail_closed_reason, str(expected_runner_pid))
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        "raise SystemExit(run_guardian(sys.argv[3:], expected_runner_pid=int(sys.argv[2])))"
    )
    return (sys.executable, "-I", "-c", code, str(SRC_ROOT), str(expected_runner_pid), *command)


def _winner_proof() -> dict[str, Any]:
    return {
        "cell_incarnation": "cell-1",
        "rev": 3,
        "tx_id": "tx-win-1",
        "commit_nonce": "1" * 32,
    }


class _FakeGatePort:
    def __init__(
        self,
        *,
        result_factory: Any,
        task_env_doc: Mapping[str, Any] | None = None,
        progress_env: Mapping[str, str] | None = None,
    ) -> None:
        self._result_factory = result_factory
        self._task_env_doc = task_env_doc
        self._progress_env = progress_env
        self.consume_calls: int = 0
        self.load_task_env_calls: int = 0
        self.prepare_progress_calls: int = 0
        self.lock_stack_empty_during_consume: bool | None = None

    def consume_launch(self, claimant: LaunchClaimant) -> ConsumeLaunchResult:
        self.consume_calls += 1
        assert_lock_stack_empty()
        self.lock_stack_empty_during_consume = True
        return self._result_factory(claimant)

    def load_task_env(self, task_id: TaskId, submission_op_id: OperationId) -> Mapping[str, Any] | None:
        self.load_task_env_calls += 1
        assert_lock_stack_empty()
        return self._task_env_doc

    def prepare_progress_env(
        self,
        payload: LaunchExecutionPayload,
        *,
        wrapper_start_ticks: int,
    ) -> Mapping[str, str] | None:
        self.prepare_progress_calls += 1
        assert_lock_stack_empty()
        return self._progress_env


def _wait_for_file(path: Path, *, timeout_s: float = 10.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            if content:
                return content
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for non-empty file {path}")


def test_runner_guardian_child_end_to_end_and_env_delivery(tmp_path: Path) -> None:
    env_dump_path = tmp_path / "child_env.json"
    child_code = (
        "import json, os, sys; "
        "from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps(dict(os.environ)), encoding='utf-8'); "
        "print('child-ok')"
    )
    payload = _make_payload(
        tmp_path,
        command=(sys.executable, "-c", child_code, str(env_dump_path)),
        assigned_gpus=(0, 2),
        is_cpu_only=False,
    )
    task_env_doc = _make_task_env_doc(
        explicit_env={"CUSTOM_TRAIN_FLAG": "enabled-42"},
        captured_present={"HF_ENDPOINT": "https://mirror.example"},
    )
    progress_env = {"QEXP_PROGRESS_PATH": str(tmp_path / "progress.json")}
    gate = _FakeGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof=_winner_proof(),
        ),
        task_env_doc=task_env_doc,
        progress_env=progress_env,
    )
    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "BASE_KEEP": "yes",
        "QEXP_GUARDIAN_TARGET_STALE": "must-not-leak",
        "QEXP_PROGRESS_STALE": "must-not-leak",
    }

    outcome = run_attempt(
        machine_root=tmp_path,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=_test_guardian_builder,
        base_env=base_env,
    )

    assert isinstance(outcome, RunnerRunOutcome)
    assert outcome.status == "completed"
    assert outcome.exit_code == 0
    assert outcome.runner_nonce == _NONCE_1
    assert outcome.registration_written is True
    assert outcome.exit_written is True
    assert outcome.reason is None
    assert gate.consume_calls == 1
    assert gate.load_task_env_calls == 1
    assert gate.prepare_progress_calls == 1
    assert gate.lock_stack_empty_during_consume is True
    assert_lock_stack_empty()

    pending = read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    aborted = read_launch_aborted(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    intent = read_launch_intent(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    reg = read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    exit_rec = read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID)

    assert pending is not None and pending.schema_version == EVIDENCE_SCHEMA_VERSION
    assert aborted is None
    assert intent is not None and intent.schema_version == EVIDENCE_SCHEMA_VERSION
    assert intent.claimant == pending.claimant
    assert reg is not None and reg.schema_version == EVIDENCE_SCHEMA_VERSION
    assert reg.runner_nonce == _NONCE_1
    assert reg.assigned_gpus == (0, 2)
    assert exit_rec is not None and exit_rec.schema_version == EVIDENCE_SCHEMA_VERSION
    assert exit_rec.observed_exit_code == 0
    assert exit_rec.signal is None
    assert exit_rec.process_identity == reg.process_identity

    child_env = json.loads(env_dump_path.read_text(encoding="utf-8"))
    assert child_env["CUDA_VISIBLE_DEVICES"] == "0,2"
    assert child_env["CUSTOM_TRAIN_FLAG"] == "enabled-42"
    assert child_env["HF_ENDPOINT"] == "https://mirror.example"
    assert child_env["BASE_KEEP"] == "yes"
    assert child_env["QEXP_PROGRESS_PATH"] == progress_env["QEXP_PROGRESS_PATH"]
    assert "QEXP_GUARDIAN_TARGET_STALE" not in child_env
    assert "QEXP_PROGRESS_STALE" not in child_env
    assert not any(k.startswith("QEXP_GUARDIAN_TARGET_") for k in child_env)
    assert "child-ok" in payload.shared_log_path.read_text(encoding="utf-8")


def test_guardian_direct_dead_parent_fail_closed_redaction_and_sigterm_forward(
    tmp_path: Path,
) -> None:
    # Run direct guardian entrypoints in isolated child processes so setsid /
    # PR_SET_PDEATHSIG / PR_SET_CHILD_SUBREAPER never mutate the pytest worker.
    def _run_guardian_child(code: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", "-c", code, str(SRC_ROOT)],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
            start_new_session=True,
        )

    # Already-mismatched parent PID must not spawn child.
    dead_parent_proc = _run_guardian_child(
        "import os, sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        "raise SystemExit(run_guardian((sys.executable, '-c', \"raise RuntimeError('must not run')\"), "
        "expected_runner_pid=os.getpid() + 999_999, "
        "target_env={'PATH': os.environ.get('PATH', '/usr/bin:/bin')}))"
    )
    assert dead_parent_proc.returncode == 128 + int(signal.SIGUSR1)

    # run_guardian_fail_closed returns EX_CONFIG(78) and redacts KEY=VALUE secrets.
    fail_closed_proc = _run_guardian_child(
        "import os, sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian_fail_closed; "
        "raise SystemExit(run_guardian_fail_closed("
        "'task_env invalid API_KEY=supersecretvalue TOKEN=abc123\\nnewline', "
        "expected_runner_pid=os.getppid()))"
    )
    assert fail_closed_proc.returncode == EX_CONFIG
    stderr = fail_closed_proc.stderr
    assert "fail-closed:" in stderr
    assert "supersecretvalue" not in stderr
    assert "abc123" not in stderr
    assert "API_KEY=<redacted>" in stderr
    assert "TOKEN=<redacted>" in stderr

    # Non-zero child exit code propagates verbatim.
    nonzero_proc = _run_guardian_child(
        "import os, sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        "raise SystemExit(run_guardian((sys.executable, '-c', 'raise SystemExit(42)'), "
        "expected_runner_pid=os.getppid(), "
        "target_env={'PATH': os.environ.get('PATH', '/usr/bin:/bin')}))"
    )
    assert nonzero_proc.returncode == 42

    # SIGTERM received by guardian forwards to child and returns 128 + SIGTERM.
    ready_file = tmp_path / "guardian_sigterm_ready"
    forward_script = """
import os, signal, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
ready_path = sys.argv[2]
from qqtools.plugins.qexp.execution.guardian import run_guardian
rc = run_guardian(
    [
        sys.executable,
        "-c",
        "from pathlib import Path; import sys, time; Path(sys.argv[1]).write_text('ready'); time.sleep(60)",
        ready_path,
    ],
    expected_runner_pid=os.getppid(),
    target_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
)
raise SystemExit(rc)
"""
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", forward_script, str(SRC_ROOT), str(ready_file)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_file.exists(), "Guardian child did not start in time"
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
    assert rc == 128 + int(signal.SIGTERM)


@pytest.mark.parametrize("block_sigusr1", [False, True])
def test_sigkill_runner_triggers_guardian_pdeathsig_and_kills_entire_process_group(
    tmp_path: Path,
    block_sigusr1: bool,
) -> None:
    ready_file = tmp_path / "tree_ready.json"
    grandchild_code = "import time; time.sleep(60)"
    child_code = (
        "import json, os, subprocess, sys, time; "
        "from pathlib import Path; "
        "gc = subprocess.Popen([sys.executable, '-c', sys.argv[2]]); "
        "Path(sys.argv[1]).write_text(json.dumps({"
        "'child_pid': os.getpid(), 'grandchild_pid': gc.pid, 'pgid': os.getpgrp()"
        "}), encoding='utf-8'); "
        "time.sleep(60)"
    )
    runner_script = """
import signal, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
if sys.argv[6] == "1":
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import (
    ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,
    LaunchId, MachineName, Nonce, ProjectId, RuntimeId, TaskId,
)
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

src_root = sys.argv[1]
machine_root = Path(sys.argv[2])
ready_file = sys.argv[3]
child_code = sys.argv[4]
grandchild_code = sys.argv[5]

task_id = TaskId("0123456789ab")
seed = RunnerClaimantSeed(
    runtime_id=RuntimeId("a" * 64),
    project_id=ProjectId("proj-alpha"),
    binding_gen=Incarnation("inc-1"),
    acquisition_id=AcquisitionId("acq-1"),
    task_id=task_id,
    attempt_id=AttemptId(task_id, 1),
    attempt_number=1,
    fencing_token=FencingToken(7),
    launch_id=LaunchId("b" * 32),
)
payload = LaunchExecutionPayload(
    project_id=seed.project_id,
    task_id=seed.task_id,
    attempt_id=seed.attempt_id,
    attempt_number=seed.attempt_number,
    acquisition_id=seed.acquisition_id,
    fencing_token=seed.fencing_token,
    launch_id=seed.launch_id,
    machine_name=MachineName("gpu-node-1"),
    group_name=None,
    command=(sys.executable, "-c", child_code, ready_file, grandchild_code),
    working_directory=str(machine_root),
    assigned_gpus=(),
    is_cpu_only=True,
    submission_op_id=None,
    shared_log_path=machine_root / "logs" / "pdeath.log",
)

class Port:
    def consume_launch(self, claimant):
        assert_lock_stack_empty()
        return ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof={"cell_incarnation": "c1", "rev": 1, "tx_id": "t1", "commit_nonce": "1" * 32},
        )
    def load_task_env(self, task_id, op_id):
        return None
    def prepare_progress_env(self, payload, *, wrapper_start_ticks):
        return None

def builder(command, expected_runner_pid, fail_closed_reason):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        "raise SystemExit(run_guardian(sys.argv[3:], expected_runner_pid=int(sys.argv[2])))"
    )
    return (sys.executable, "-I", "-c", code, src_root, str(expected_runner_pid), *command)

run_attempt(
    machine_root=machine_root,
    seed=seed,
    gate_port=Port(),
    runner_nonce=Nonce("c" * 32),
    guardian_command_builder=builder,
)
"""
    runner_proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            runner_script,
            str(SRC_ROOT),
            str(tmp_path),
            str(ready_file),
            child_code,
            grandchild_code,
            "1" if block_sigusr1 else "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        info = json.loads(_wait_for_file(ready_file, timeout_s=10.0))
        child_pid = int(info["child_pid"])
        grandchild_pid = int(info["grandchild_pid"])
        pgid = int(info["pgid"])

        # Wait until registration.json is written so we hold exact ProcessIdentity.
        reg_deadline = time.monotonic() + 5.0
        reg = None
        while time.monotonic() < reg_deadline:
            reg = read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
            if reg is not None:
                break
            time.sleep(0.02)
        assert reg is not None
        assert reg.process_identity.process_group_id == pgid
        assert probe_process_group(reg.process_identity).verdict is ProbeVerdict.ALIVE

        # SIGKILL runner -> guardian receives SIGUSR1 and SIGKILLs the entire process group.
        os.kill(runner_proc.pid, signal.SIGKILL)
        runner_proc.wait(timeout=5.0)

        def _alive_non_zombie(pid: int) -> bool:
            obs = observe_process_identity(pid)
            return obs.state == "present" and obs.stat is not None and obs.stat.state_char != "Z"

        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            grp_verdict = probe_process_group(reg.process_identity).verdict
            child_alive = _alive_non_zombie(child_pid)
            grandchild_alive = _alive_non_zombie(grandchild_pid)
            if grp_verdict is ProbeVerdict.ABSENT and not child_alive and not grandchild_alive:
                break
            time.sleep(0.03)
        else:
            pytest.fail(
                f"guardian process group {pgid} survived runner SIGKILL beyond 2s "
                f"(block_sigusr1={block_sigusr1}, verdict={probe_process_group(reg.process_identity)}, "
                f"child_alive={_alive_non_zombie(child_pid)}, "
                f"grandchild_alive={_alive_non_zombie(grandchild_pid)})"
            )
    finally:
        if runner_proc.poll() is None:
            runner_proc.kill()
            runner_proc.wait(timeout=5.0)
        # Safety cleanup if a test assertion failed before guardian fired.
        try:
            os.killpg(int(info["pgid"]), signal.SIGKILL)  # type: ignore[possibly-undefined]
        except Exception:
            pass


def test_sigkill_mock_agent_preserves_detached_runner_guardian_and_child(tmp_path: Path) -> None:
    agent_ready = tmp_path / "agent_ready.json"
    release_marker = tmp_path / "release.flag"
    child_done = tmp_path / "child_done.txt"

    child_code = (
        "import os, sys, time; "
        "from pathlib import Path; "
        "release = Path(sys.argv[1]); "
        "done = Path(sys.argv[2]); "
        "deadline = time.monotonic() + 15.0; "
        "\nwhile not release.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "assert release.exists(), 'release marker never appeared'\n"
        "done.write_text(str(os.getpid()), encoding='utf-8')\n"
    )
    runner_script = """
import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import (
    ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,
    LaunchId, MachineName, Nonce, ProjectId, RuntimeId, TaskId,
)
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

src_root = sys.argv[1]
machine_root = Path(sys.argv[2])
agent_ready = Path(sys.argv[3])
release_marker = sys.argv[4]
child_done = sys.argv[5]
child_code = sys.argv[6]

task_id = TaskId("0123456789ab")
seed = RunnerClaimantSeed(
    runtime_id=RuntimeId("a" * 64),
    project_id=ProjectId("proj-alpha"),
    binding_gen=Incarnation("inc-1"),
    acquisition_id=AcquisitionId("acq-1"),
    task_id=task_id,
    attempt_id=AttemptId(task_id, 1),
    attempt_number=1,
    fencing_token=FencingToken(7),
    launch_id=LaunchId("b" * 32),
)
payload = LaunchExecutionPayload(
    project_id=seed.project_id,
    task_id=seed.task_id,
    attempt_id=seed.attempt_id,
    attempt_number=seed.attempt_number,
    acquisition_id=seed.acquisition_id,
    fencing_token=seed.fencing_token,
    launch_id=seed.launch_id,
    machine_name=MachineName("gpu-node-1"),
    group_name=None,
    command=(sys.executable, "-c", child_code, release_marker, child_done),
    working_directory=str(machine_root),
    assigned_gpus=(),
    is_cpu_only=True,
    submission_op_id=None,
    shared_log_path=machine_root / "logs" / "independent.log",
)

class Port:
    def consume_launch(self, claimant):
        assert_lock_stack_empty()
        return ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof={"cell_incarnation": "c1", "rev": 1, "tx_id": "t1", "commit_nonce": "1" * 32},
        )
    def load_task_env(self, task_id, op_id):
        return None
    def prepare_progress_env(self, payload, *, wrapper_start_ticks):
        return None

def builder(command, expected_runner_pid, fail_closed_reason):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.execution.guardian import run_guardian; "
        "raise SystemExit(run_guardian(sys.argv[3:], expected_runner_pid=int(sys.argv[2])))"
    )
    return (sys.executable, "-I", "-c", code, src_root, str(expected_runner_pid), *command)

agent_ready.write_text(json.dumps({"runner_pid": os.getpid()}), encoding="utf-8")
run_attempt(
    machine_root=machine_root,
    seed=seed,
    gate_port=Port(),
    runner_nonce=Nonce("c" * 32),
    guardian_command_builder=builder,
)
"""
    mock_agent_script = """
import subprocess, sys, time
runner = subprocess.Popen(
    [sys.executable, "-I", "-c", sys.argv[1], *sys.argv[2:]],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
time.sleep(60)
"""
    agent_proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            mock_agent_script,
            runner_script,
            str(SRC_ROOT),
            str(tmp_path),
            str(agent_ready),
            str(release_marker),
            str(child_done),
            child_code,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    reg = None
    try:
        # Wait until runner has spawned guardian and persisted registration.json.
        reg_deadline = time.monotonic() + 10.0
        while time.monotonic() < reg_deadline:
            reg = read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
            if reg is not None:
                break
            time.sleep(0.02)
        assert reg is not None
        assert reg.process_identity.wrapper_pid is not None
        assert reg.process_identity.wrapper_start_ticks is not None

        # SIGKILL mock-Agent -> runner, guardian, and training child MUST survive untouched.
        os.kill(agent_proc.pid, signal.SIGKILL)
        agent_proc.wait(timeout=5.0)
        time.sleep(0.3)

        runner_probe = probe_wrapper_process(
            host_id=reg.process_identity.host_id,
            boot_id=reg.process_identity.boot_id,
            pid_ns=reg.process_identity.pid_ns,
            pid=reg.process_identity.wrapper_pid,
            start_ticks=reg.process_identity.wrapper_start_ticks,
        )
        group_probe = probe_process_group(reg.process_identity)
        assert runner_probe.verdict is ProbeVerdict.ALIVE
        assert group_probe.verdict is ProbeVerdict.ALIVE

        # Allow the training child to finish cleanly and verify exit.json is persisted.
        release_marker.write_text("go", encoding="utf-8")
        exit_deadline = time.monotonic() + 10.0
        exit_rec = None
        while time.monotonic() < exit_deadline:
            exit_rec = read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
            if exit_rec is not None:
                break
            time.sleep(0.03)
        assert exit_rec is not None
        assert exit_rec.observed_exit_code == 0
        assert exit_rec.signal is None
        assert exit_rec.process_identity == reg.process_identity
        assert child_done.is_file()
    finally:
        release_marker.write_text("go", encoding="utf-8")
        if agent_proc.poll() is None:
            agent_proc.kill()
            agent_proc.wait(timeout=5.0)
        if reg is not None:
            try:
                os.killpg(reg.process_identity.process_group_id, signal.SIGKILL)
            except OSError:
                pass


def test_revoked_seals_launch_aborted_without_fork(tmp_path: Path) -> None:
    builder_calls = 0

    def _forbid_builder(cmd: Sequence[str], pid: int, reason: str | None) -> Sequence[str]:
        nonlocal builder_calls
        builder_calls += 1
        raise AssertionError("guardian builder must not be called on REVOKED")

    gate = _FakeGatePort(
        result_factory=lambda _claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.REVOKED,
            revocation_proof={"release_due": True, "tx_id": "tx-rev-1"},
            reason=ReasonRef("project", "superseded_before_consume"),
        )
    )

    outcome = run_attempt(
        machine_root=tmp_path,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=_forbid_builder,
    )

    assert outcome.status == "revoked"
    assert outcome.exit_code == 0
    assert outcome.runner_nonce == _NONCE_1
    assert outcome.registration_written is False
    assert outcome.exit_written is False
    assert gate.consume_calls == 1
    assert gate.lock_stack_empty_during_consume is True
    assert builder_calls == 0
    assert_lock_stack_empty()

    assert read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is not None
    aborted = read_launch_aborted(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert aborted is not None
    assert aborted.status == "REVOKED"
    assert aborted.runner_nonce == _NONCE_1
    assert aborted.launch_id == _LAUNCH_ID
    assert aborted.revocation_proof is not None
    assert aborted.revocation_proof["tx_id"] == "tx-rev-1"
    assert read_launch_intent(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None


@pytest.mark.parametrize(
    ("consume_status", "expected_status", "expected_exit_code"),
    [
        (ConsumeLaunchStatus.ALREADY_CONSUMED, "already_consumed", 0),
        (ConsumeLaunchStatus.UNKNOWN, "unknown_consume", 1),
    ],
)
def test_already_consumed_and_unknown_never_fork_or_write_intent_exit(
    tmp_path: Path,
    consume_status: ConsumeLaunchStatus,
    expected_status: str,
    expected_exit_code: int,
) -> None:
    builder_calls = 0

    def _forbid_builder(cmd: Sequence[str], pid: int, reason: str | None) -> Sequence[str]:
        nonlocal builder_calls
        builder_calls += 1
        raise AssertionError(f"guardian builder must not be called on {consume_status}")

    gate = _FakeGatePort(
        result_factory=lambda _claimant: ConsumeLaunchResult(
            status=consume_status,
            reason=ReasonRef("project", "consume_unavailable")
            if consume_status is ConsumeLaunchStatus.UNKNOWN
            else None,
        )
    )

    outcome = run_attempt(
        machine_root=tmp_path,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=_forbid_builder,
    )

    assert outcome.status == expected_status
    assert outcome.exit_code == expected_exit_code
    assert outcome.registration_written is False
    assert outcome.exit_written is False
    assert gate.consume_calls == 1
    assert gate.lock_stack_empty_during_consume is True
    assert builder_calls == 0
    assert_lock_stack_empty()

    assert read_intent_pending(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is not None
    assert read_launch_aborted(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_launch_intent(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None


def test_duplicate_runner_race_and_pre_aborted_gate_skip_consume_and_fork(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.execution.evidence import IntentPendingRecord
    from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts

    host_id, boot_id, pid_ns, pid, ticks = current_process_identity_parts()
    winner_claimant = LaunchClaimant(
        runtime_id=_RUNTIME_A,
        project_id=_PROJECT_ID,
        binding_gen=Incarnation("inc-1"),
        acquisition_id=_ACQ_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=FencingToken(7),
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE_1,
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=pid,
        wrapper_start_ticks=ticks,
    )
    claim_intent_pending(
        machine_root=tmp_path,
        record=IntentPendingRecord(
            task_id=_TASK_ID,
            attempt_number=1,
            claimant=winner_claimant,
            created_at=_TIMESTAMP,
        ),
    )

    gate = _FakeGatePort(
        result_factory=lambda _claimant: (_ for _ in ()).throw(AssertionError("consume_launch must not run"))
    )

    def _forbid_builder(cmd: Sequence[str], wrapper_pid: int, reason: str | None) -> Sequence[str]:
        raise AssertionError("guardian builder must not be called")

    outcome = run_attempt(
        machine_root=tmp_path,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_2,
        guardian_command_builder=_forbid_builder,
    )
    assert outcome.status == "already_claimed"
    assert outcome.exit_code == 0
    assert outcome.runner_nonce == _NONCE_2
    assert outcome.registration_written is False
    assert outcome.exit_written is False
    assert outcome.reason == ExecutionReasonCode.ALREADY_CLAIMED_BY_OTHER.to_ref()
    assert gate.consume_calls == 0
    assert read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert_lock_stack_empty()

    # Pre-sealed launch_aborted.json also prevents consume_launch and fork.
    aborted_root = tmp_path / "pre-aborted"
    seal_launch_aborted(
        machine_root=aborted_root,
        record=LaunchAbortedRecord(
            status="COMPENSATED_CLOSED",
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            attempt_id=_ATTEMPT_ID,
            acquisition_id=_ACQ_ID,
            fencing_token=FencingToken(7),
            launch_id=_LAUNCH_ID,
            runner_nonce=_NONCE_1,
            cause="creator_dead_before_intent",
            revocation_proof=None,
            sealed_by_instance_id=_INSTANCE_ID,
            created_at=_TIMESTAMP,
        ),
    )
    aborted_outcome = run_attempt(
        machine_root=aborted_root,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_2,
        guardian_command_builder=_forbid_builder,
    )
    assert aborted_outcome.status == "launch_aborted"
    assert aborted_outcome.exit_code == 0
    assert gate.consume_calls == 0
    assert read_registration(aborted_root, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_exit(aborted_root, _PROJECT_ID, _ATTEMPT_ID) is None


@pytest.mark.parametrize("tamper_kind", ["bad_digest", "reserved_key_smuggling"])
def test_task_env_error_uses_fail_closed_guardian_exit_78_with_full_evidence(
    tmp_path: Path,
    tamper_kind: str,
) -> None:
    payload = _make_payload(
        tmp_path,
        command=(sys.executable, "-c", "raise RuntimeError('child must not execute')"),
        assigned_gpus=(0,),
        is_cpu_only=False,
    )
    if tamper_kind == "bad_digest":
        bad_doc = _make_task_env_doc(explicit_env={"OK_KEY": "1"})
        bad_doc["captured_present"] = {"HF_ENDPOINT": "https://tampered.example"}
    else:
        bad_doc = _make_task_env_doc(explicit_env={"CUDA_VISIBLE_DEVICES": "0,1"})

    gate = _FakeGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof=_winner_proof(),
        ),
        task_env_doc=bad_doc,
    )

    outcome = run_attempt(
        machine_root=tmp_path,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=_test_guardian_builder,
    )

    assert outcome.status == "fail_closed"
    assert outcome.exit_code == EX_CONFIG
    assert outcome.registration_written is True
    assert outcome.exit_written is True
    assert outcome.reason == ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref()
    assert gate.consume_calls == 1
    assert gate.lock_stack_empty_during_consume is True
    assert_lock_stack_empty()

    reg = read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    exit_rec = read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert reg is not None
    assert exit_rec is not None
    assert exit_rec.observed_exit_code == EX_CONFIG
    assert exit_rec.signal is None
    assert exit_rec.process_identity == reg.process_identity
    assert "fail-closed:" in payload.shared_log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("error_kind", ["json_decode", "strict_json"])
def test_load_task_env_decode_errors_fail_closed_with_exit_78(
    tmp_path: Path,
    error_kind: str,
) -> None:
    sentinel = tmp_path / "must_not_exist.flag"
    payload = _make_payload(
        tmp_path,
        command=(sys.executable, "-c", f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')"),
        assigned_gpus=(0,),
        is_cpu_only=False,
    )

    class _ErrorGatePort(_FakeGatePort):
        def load_task_env(self, task_id: TaskId, submission_op_id: OperationId) -> Mapping[str, Any] | None:
            self.load_task_env_calls += 1
            assert_lock_stack_empty()
            if error_kind == "json_decode":
                raise json.JSONDecodeError("bad task_env JSON", "{corrupt", 1)
            raise StrictJsonError("duplicate_key", "duplicate key in task_env")

    gate = _ErrorGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof=_winner_proof(),
        )
    )

    outcome = run_attempt(
        machine_root=tmp_path,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=_test_guardian_builder,
    )

    assert outcome.status == "fail_closed"
    assert outcome.exit_code == EX_CONFIG
    assert outcome.registration_written is True
    assert outcome.exit_written is True
    assert outcome.reason == ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref()
    assert not sentinel.exists()
    reg = read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    exit_rec = read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert reg is not None
    assert exit_rec is not None
    assert exit_rec.observed_exit_code == EX_CONFIG
    assert exit_rec.signal is None
    assert exit_rec.process_identity == reg.process_identity
    log_text = payload.shared_log_path.read_text(encoding="utf-8")
    expected_tag = "JSONDecodeError" if error_kind == "json_decode" else "StrictJsonError"
    assert f"task_env_error:{expected_tag}" in log_text


@pytest.mark.parametrize(
    ("path_kind", "expected_tag"),
    [
        ("dangling_symlink", "SymlinkRejectedError"),
        ("directory", "InvalidFileTypeError"),
    ],
)
def test_load_task_env_real_reader_storage_errors_fail_closed_with_exit_78(
    tmp_path: Path,
    path_kind: str,
    expected_tag: str,
) -> None:
    sentinel = tmp_path / "must_not_run.flag"
    payload = _make_payload(
        tmp_path,
        command=(sys.executable, "-c", f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')"),
        assigned_gpus=(0,),
        is_cpu_only=False,
    )
    target_path = tmp_path / f"task_env_{path_kind}"
    if path_kind == "dangling_symlink":
        target_path.symlink_to(tmp_path / "missing_target.json")
    else:
        target_path.mkdir()

    class _RealReaderGatePort(_FakeGatePort):
        def load_task_env(self, task_id: TaskId, submission_op_id: OperationId) -> Mapping[str, Any] | None:
            self.load_task_env_calls += 1
            assert_lock_stack_empty()
            return read_json_limited(target_path, max_bytes=65_536)

    gate = _RealReaderGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof=_winner_proof(),
        )
    )

    outcome = run_attempt(
        machine_root=tmp_path,
        seed=_make_seed(),
        gate_port=gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=None,
        base_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )

    assert outcome.status == "fail_closed"
    assert outcome.exit_code == EX_CONFIG
    assert outcome.registration_written is True
    assert outcome.exit_written is True
    assert outcome.reason == ExecutionReasonCode.FAIL_CLOSED_GUARDIAN.to_ref()
    assert not sentinel.exists()
    reg = read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    exit_rec = read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID)
    assert reg is not None
    assert exit_rec is not None
    assert exit_rec.observed_exit_code == EX_CONFIG
    assert exit_rec.signal is None
    assert exit_rec.process_identity == reg.process_identity
    assert f"task_env_error:{expected_tag}" in payload.shared_log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda p: LockOrderViolationError("bad lock order"),
        lambda p: MutationFenceError("fence active"),
        lambda p: ReadOnlyViolationError("read-only mode"),
        lambda p: IoBoundaryViolationError(p, "root_io_forbidden"),
    ],
)
def test_load_task_env_unrelated_storage_errors_propagate_uncaught(
    tmp_path: Path,
    error_factory: Any,
) -> None:
    payload = _make_payload(
        tmp_path,
        command=(sys.executable, "-c", "raise RuntimeError('must not run')"),
        assigned_gpus=(),
        is_cpu_only=True,
    )
    injected_error = error_factory(tmp_path)

    class _BoomGatePort(_FakeGatePort):
        def load_task_env(self, task_id: TaskId, submission_op_id: OperationId) -> Mapping[str, Any] | None:
            raise injected_error

    def _forbid_builder(cmd: Sequence[str], wrapper_pid: int, reason: str | None) -> Sequence[str]:
        raise AssertionError("guardian builder must not be called on unrelated storage error")

    gate = _BoomGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=payload,
            winner_proof=_winner_proof(),
        )
    )

    with pytest.raises(type(injected_error)):
        run_attempt(
            machine_root=tmp_path,
            seed=_make_seed(),
            gate_port=gate,
            runner_nonce=_NONCE_1,
            guardian_command_builder=_forbid_builder,
        )
    assert read_registration(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None
    assert read_exit(tmp_path, _PROJECT_ID, _ATTEMPT_ID) is None


def test_default_guardian_isolates_poisoned_python_env_and_detects_bootstrap_failure(tmp_path: Path) -> None:
    empty_home = tmp_path / "empty_pythonhome"
    empty_home.mkdir()
    bogus_pypath = tmp_path / "bogus_pythonpath"
    bogus_pypath.mkdir()
    poisoned_base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHOME": str(empty_home),
        "PYTHONPATH": str(bogus_pypath),
        "KEEP_BASE": "1",
    }

    # Fail-closed malformed JSON with poisoned PYTHONHOME/PYTHONPATH still exits EX_CONFIG(78).
    fc_root = tmp_path / "poisoned-fail-closed"
    fc_root.mkdir()
    sentinel = fc_root / "must_not_run.flag"
    fc_payload = _make_payload(
        fc_root,
        command=(sys.executable, "-c", f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')"),
        assigned_gpus=(),
        is_cpu_only=True,
    )

    class _BadJsonGate(_FakeGatePort):
        def load_task_env(self, task_id: TaskId, submission_op_id: OperationId) -> Mapping[str, Any] | None:
            raise json.JSONDecodeError("broken", "{", 0)

    fc_outcome = run_attempt(
        machine_root=fc_root,
        seed=_make_seed(),
        gate_port=_BadJsonGate(
            result_factory=lambda claimant: ConsumeLaunchResult(
                status=ConsumeLaunchStatus.FIRST_GRANTED,
                claimant=claimant,
                payload=fc_payload,
                winner_proof=_winner_proof(),
            )
        ),
        runner_nonce=_NONCE_1,
        guardian_command_builder=None,
        base_env=poisoned_base_env,
    )
    assert fc_outcome.status == "fail_closed"
    assert fc_outcome.exit_code == EX_CONFIG
    assert fc_outcome.registration_written is True
    assert fc_outcome.exit_written is True
    assert not sentinel.exists()
    fc_reg = read_registration(fc_root, _PROJECT_ID, _ATTEMPT_ID)
    fc_exit = read_exit(fc_root, _PROJECT_ID, _ATTEMPT_ID)
    assert fc_reg is not None and fc_exit is not None
    assert fc_exit.observed_exit_code == EX_CONFIG
    assert fc_exit.signal is None
    assert fc_exit.process_identity == fc_reg.process_identity
    assert "task_env_error:JSONDecodeError" in fc_payload.shared_log_path.read_text(encoding="utf-8")

    # Normal launch with poisoned PYTHONHOME/PYTHONPATH boots guardian cleanly and
    # delivers the exact intended target_env verbatim to the training child.
    normal_root = tmp_path / "poisoned-normal"
    normal_root.mkdir()
    env_dump = normal_root / "env_dump.txt"
    sh_script = (
        'printf "PYTHONHOME=%s\\nPYTHONPATH=%s\\nDEFAULT_PATH_FLAG=%s\\nKEEP_BASE=%s\\n'
        'CUDA_VISIBLE_DEVICES=%s\\nLEAKED=%s\\n" '
        '"$PYTHONHOME" "$PYTHONPATH" "$DEFAULT_PATH_FLAG" "$KEEP_BASE" '
        '"$CUDA_VISIBLE_DEVICES" "${QEXP_GUARDIAN_TARGET_PATH:-}" > "$1"'
    )
    normal_payload = _make_payload(
        normal_root,
        command=("/bin/sh", "-c", sh_script, "sh", str(env_dump)),
        assigned_gpus=(),
        is_cpu_only=True,
    )
    normal_gate = _FakeGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=normal_payload,
            winner_proof=_winner_proof(),
        ),
        task_env_doc=_make_task_env_doc(explicit_env={"DEFAULT_PATH_FLAG": "works"}),
    )
    normal_outcome = run_attempt(
        machine_root=normal_root,
        seed=_make_seed(),
        gate_port=normal_gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=None,
        base_env={**poisoned_base_env, "QEXP_GUARDIAN_TARGET_PATH": "stale-leak"},
    )
    assert normal_outcome.status == "completed"
    assert normal_outcome.exit_code == 0
    assert normal_outcome.registration_written is True
    assert normal_outcome.exit_written is True
    dumped = dict(line.split("=", 1) for line in env_dump.read_text(encoding="utf-8").splitlines())
    assert dumped["PYTHONHOME"] == str(empty_home)
    assert dumped["PYTHONPATH"] == str(bogus_pypath)
    assert str(SRC_ROOT) not in dumped["PYTHONPATH"]
    assert dumped["DEFAULT_PATH_FLAG"] == "works"
    assert dumped["KEEP_BASE"] == "1"
    assert dumped["CUDA_VISIBLE_DEVICES"] == ""
    assert dumped["LEAKED"] == ""

    # Guardian failing to exit EX_CONFIG(78) during a fail-closed launch must NOT
    # be misclassified as confirmed EX_CONFIG handling.
    boot_root = tmp_path / "bootstrap-fail"
    boot_root.mkdir()
    boot_payload = _make_payload(
        boot_root,
        command=(sys.executable, "-c", "pass"),
        assigned_gpus=(),
        is_cpu_only=True,
    )
    with pytest.raises(ExecutionError) as boot_exc:
        run_attempt(
            machine_root=boot_root,
            seed=_make_seed(),
            gate_port=_BadJsonGate(
                result_factory=lambda claimant: ConsumeLaunchResult(
                    status=ConsumeLaunchStatus.FIRST_GRANTED,
                    claimant=claimant,
                    payload=boot_payload,
                    winner_proof=_winner_proof(),
                )
            ),
            runner_nonce=_NONCE_1,
            guardian_command_builder=lambda _cmd, _pid, _reason: (sys.executable, "-I", "-c", "raise SystemExit(1)"),
        )
    assert boot_exc.value.code == "guardian_bootstrap_failed"
    assert boot_exc.value.details["observed_exit_code"] == 1
    assert boot_exc.value.details["fail_closed_confirmed"] is False
    boot_reg = read_registration(boot_root, _PROJECT_ID, _ATTEMPT_ID)
    boot_exit = read_exit(boot_root, _PROJECT_ID, _ATTEMPT_ID)
    assert boot_reg is not None and boot_exit is not None
    assert boot_exit.observed_exit_code == 1
    assert boot_exit.process_identity == boot_reg.process_identity


@pytest.mark.parametrize("closed_fds", [(0,), (0, 1), (0, 1, 2)])
def test_default_guardian_with_closed_standard_streams_preserves_child_env_and_closes_fds(
    tmp_path: Path,
    closed_fds: tuple[int, ...],
) -> None:
    empty_home = tmp_path / "empty_pythonhome"
    empty_home.mkdir()
    bogus_pypath = tmp_path / "bogus_pythonpath"
    bogus_pypath.mkdir()
    machine_root = tmp_path / "machine"
    machine_root.mkdir()
    env_dump = machine_root / "env_dump.txt"
    report_path = tmp_path / "runner_report.json"
    progress_path = machine_root / "progress.json"

    sh_script = (
        'printf "PYTHONHOME=%s\\nPYTHONPATH=%s\\nCLOSED_FD_FLAG=%s\\nHF_ENDPOINT=%s\\n'
        'KEEP_BASE=%s\\nQEXP_PROGRESS_PATH=%s\\nCUDA_VISIBLE_DEVICES=%s\\nLEAKED=%s\\n" '
        '"$PYTHONHOME" "$PYTHONPATH" "$CLOSED_FD_FLAG" "$HF_ENDPOINT" "$KEEP_BASE" '
        '"$QEXP_PROGRESS_PATH" "$CUDA_VISIBLE_DEVICES" "${QEXP_GUARDIAN_TARGET_PATH-__UNSET__}" > "$1"'
    )
    runner_script = """
import errno, json, os, sys, traceback
from pathlib import Path

src_root = sys.argv[1]
machine_root = Path(sys.argv[2])
report_path = Path(sys.argv[3])
closed_fds = [int(x) for x in sys.argv[4].split(",")]
env_dump = sys.argv[5]
sh_script = sys.argv[6]
empty_home = sys.argv[7]
bogus_pypath = sys.argv[8]
progress_path = sys.argv[9]
base_path = sys.argv[10]

sys.path.insert(0, src_root)
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import (
    ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,
    LaunchId, MachineName, Nonce, OperationId, ProjectId, RuntimeId, TaskId,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_digest
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

try:
    runtime_id = RuntimeId("a" * 64)
    task_id = TaskId("0123456789ab")
    seed = RunnerClaimantSeed(
        runtime_id=runtime_id,
        project_id=ProjectId("proj-alpha"),
        binding_gen=Incarnation("inc-1"),
        acquisition_id=AcquisitionId("acq-1"),
        task_id=task_id,
        attempt_id=AttemptId(task_id, 1),
        attempt_number=1,
        fencing_token=FencingToken(7),
        launch_id=LaunchId("b" * 32),
    )
    payload = LaunchExecutionPayload(
        project_id=seed.project_id,
        task_id=seed.task_id,
        attempt_id=seed.attempt_id,
        attempt_number=seed.attempt_number,
        acquisition_id=seed.acquisition_id,
        fencing_token=seed.fencing_token,
        launch_id=seed.launch_id,
        machine_name=MachineName("gpu-node-1"),
        group_name=None,
        command=("/bin/sh", "-c", sh_script, "sh", env_dump),
        working_directory=str(machine_root),
        assigned_gpus=(1,),
        is_cpu_only=False,
        submission_op_id=OperationId("op-sub-1"),
        shared_log_path=machine_root / "logs" / "attempt.log",
    )
    env_body = {
        "schema_version": 2,
        "submitting_runtime_id": runtime_id.value,
        "captured_present": {"HF_ENDPOINT": "https://mirror.example"},
        "captured_unset": [],
        "tasks": [
            {
                "task_id": task_id.value,
                "inherit_mode": "auto",
                "explicit_env": {"CLOSED_FD_FLAG": "delivered-ok"},
            }
        ],
    }
    task_env_doc = {**env_body, "env_digest": canonical_json_digest(env_body)}

    class Port:
        def consume_launch(self, claimant):
            assert_lock_stack_empty()
            return ConsumeLaunchResult(
                status=ConsumeLaunchStatus.FIRST_GRANTED,
                claimant=claimant,
                payload=payload,
                winner_proof={"cell_incarnation": "c1", "rev": 1, "tx_id": "t1", "commit_nonce": "1" * 32},
            )

        def load_task_env(self, req_task_id, op_id):
            assert_lock_stack_empty()
            return task_env_doc

        def prepare_progress_env(self, req_payload, *, wrapper_start_ticks):
            assert_lock_stack_empty()
            return {"QEXP_PROGRESS_PATH": progress_path}

    poisoned_base_env = {
        "PATH": base_path,
        "PYTHONHOME": empty_home,
        "PYTHONPATH": bogus_pypath,
        "KEEP_BASE": "1",
        "QEXP_GUARDIAN_TARGET_PATH": "stale-leak",
    }

    def _closed_state(fds):
        state = {}
        for fd in fds:
            try:
                os.fstat(fd)
            except OSError as exc:
                state[fd] = exc.errno
            else:
                state[fd] = "open"
        return state

    for fd in closed_fds:
        os.close(fd)
    before_closed_state = _closed_state(closed_fds)
    before_fds = sorted(int(entry) for entry in os.listdir("/proc/self/fd"))
    outcome = run_attempt(
        machine_root=machine_root,
        seed=seed,
        gate_port=Port(),
        runner_nonce=Nonce("c" * 32),
        guardian_command_builder=None,
        base_env=poisoned_base_env,
    )
    after_fds = sorted(int(entry) for entry in os.listdir("/proc/self/fd"))
    after_closed_state = _closed_state(closed_fds)
    report = {
        "status": outcome.status,
        "exit_code": outcome.exit_code,
        "registration_written": outcome.registration_written,
        "exit_written": outcome.exit_written,
        "reason": None if outcome.reason is None else outcome.reason.code,
        "before_closed_state": {str(k): v for k, v in before_closed_state.items()},
        "after_closed_state": {str(k): v for k, v in after_closed_state.items()},
        "ebadf": errno.EBADF,
        "before_fds": before_fds,
        "after_fds": after_fds,
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")
except BaseException:
    report_path.write_text(json.dumps({"error": traceback.format_exc()}), encoding="utf-8")
    raise SystemExit(1)
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            runner_script,
            str(SRC_ROOT),
            str(machine_root),
            str(report_path),
            ",".join(str(fd) for fd in closed_fds),
            str(env_dump),
            sh_script,
            str(empty_home),
            str(bogus_pypath),
            str(progress_path),
            os.environ.get("PATH", "/usr/bin:/bin"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert report_path.is_file(), f"child exited {completed.returncode}: {completed.stdout}\n{completed.stderr}"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert "error" not in report, report.get("error")
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["registration_written"] is True
    assert report["exit_written"] is True
    assert report["reason"] is None
    expected_closed = {str(fd): report["ebadf"] for fd in closed_fds}
    assert report["before_closed_state"] == expected_closed
    assert report["after_closed_state"] == expected_closed
    assert report["after_fds"] == report["before_fds"], (
        f"fd leak detected for closed_fds={closed_fds}: before={report['before_fds']} after={report['after_fds']}"
    )

    reg = read_registration(machine_root, _PROJECT_ID, _ATTEMPT_ID)
    exit_rec = read_exit(machine_root, _PROJECT_ID, _ATTEMPT_ID)
    assert reg is not None and exit_rec is not None
    assert exit_rec.observed_exit_code == 0
    assert exit_rec.signal is None
    assert exit_rec.process_identity == reg.process_identity

    dumped = dict(line.split("=", 1) for line in env_dump.read_text(encoding="utf-8").splitlines())
    assert dumped == {
        "PYTHONHOME": str(empty_home),
        "PYTHONPATH": str(bogus_pypath),
        "CLOSED_FD_FLAG": "delivered-ok",
        "HF_ENDPOINT": "https://mirror.example",
        "KEEP_BASE": "1",
        "QEXP_PROGRESS_PATH": str(progress_path),
        "CUDA_VISIBLE_DEVICES": "1",
        "LEAKED": "__UNSET__",
    }
    assert str(SRC_ROOT) not in dumped["PYTHONPATH"]


def test_default_guardian_command_builder_runs_normal_and_fail_closed_end_to_end(tmp_path: Path) -> None:
    # Normal execution with guardian_command_builder=None and no PYTHONPATH in base_env.
    normal_root = tmp_path / "default-normal"
    normal_root.mkdir()
    env_dump = normal_root / "child_env.json"
    child_code = (
        "import json, os, sys; "
        "from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps(dict(os.environ)), encoding='utf-8'); "
        "print('default-guardian-ok')"
    )
    normal_payload = _make_payload(
        normal_root,
        command=(sys.executable, "-c", child_code, str(env_dump)),
        assigned_gpus=(),
        is_cpu_only=True,
    )
    normal_gate = _FakeGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=normal_payload,
            winner_proof=_winner_proof(),
        ),
        task_env_doc=_make_task_env_doc(explicit_env={"DEFAULT_PATH_FLAG": "works"}),
    )
    normal_outcome = run_attempt(
        machine_root=normal_root,
        seed=_make_seed(),
        gate_port=normal_gate,
        runner_nonce=_NONCE_1,
        guardian_command_builder=None,
        base_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "KEEP_BASE": "1"},
    )
    assert normal_outcome.status == "completed"
    assert normal_outcome.exit_code == 0
    assert normal_outcome.registration_written is True
    assert normal_outcome.exit_written is True
    child_env = json.loads(env_dump.read_text(encoding="utf-8"))
    assert child_env["DEFAULT_PATH_FLAG"] == "works"
    assert child_env["KEEP_BASE"] == "1"
    assert "PYTHONPATH" not in child_env
    assert "default-guardian-ok" in normal_payload.shared_log_path.read_text(encoding="utf-8")

    # Fail-closed EX_CONFIG(78) with guardian_command_builder=None.
    fc_root = tmp_path / "default-fail-closed"
    fc_root.mkdir()
    sentinel = fc_root / "must_not_run.flag"
    fc_payload = _make_payload(
        fc_root,
        command=(sys.executable, "-c", f"from pathlib import Path; Path({str(sentinel)!r}).write_text('ran')"),
        assigned_gpus=(),
        is_cpu_only=True,
    )

    class _BadEnvGate(_FakeGatePort):
        def load_task_env(self, task_id: TaskId, submission_op_id: OperationId) -> Mapping[str, Any] | None:
            raise json.JSONDecodeError("broken", "{", 0)

    fc_outcome = run_attempt(
        machine_root=fc_root,
        seed=_make_seed(),
        gate_port=_BadEnvGate(
            result_factory=lambda claimant: ConsumeLaunchResult(
                status=ConsumeLaunchStatus.FIRST_GRANTED,
                claimant=claimant,
                payload=fc_payload,
                winner_proof=_winner_proof(),
            )
        ),
        runner_nonce=_NONCE_1,
        guardian_command_builder=None,
        base_env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )
    assert fc_outcome.status == "fail_closed"
    assert fc_outcome.exit_code == EX_CONFIG
    assert fc_outcome.registration_written is True
    assert fc_outcome.exit_written is True
    assert not sentinel.exists()
    assert read_exit(fc_root, _PROJECT_ID, _ATTEMPT_ID) is not None
    assert "task_env_error:JSONDecodeError" in fc_payload.shared_log_path.read_text(encoding="utf-8")

    # True guardian spawn failure propagates (not masked as task_env_error).
    spawn_root = tmp_path / "spawn-fail"
    spawn_root.mkdir()
    spawn_payload = _make_payload(
        spawn_root,
        command=(sys.executable, "-c", "pass"),
        assigned_gpus=(),
        is_cpu_only=True,
    )
    spawn_gate = _FakeGatePort(
        result_factory=lambda claimant: ConsumeLaunchResult(
            status=ConsumeLaunchStatus.FIRST_GRANTED,
            claimant=claimant,
            payload=spawn_payload,
            winner_proof=_winner_proof(),
        )
    )
    with pytest.raises(FileNotFoundError):
        run_attempt(
            machine_root=spawn_root,
            seed=_make_seed(),
            gate_port=spawn_gate,
            runner_nonce=_NONCE_1,
            guardian_command_builder=lambda _cmd, _pid, _reason: ("/nonexistent-qexp-guardian-binary",),
        )


def test_runner_injects_verified_run_metadata_for_ungrouped_grouped_and_retry_launches(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.kernel import GroupName

    dump_script = (
        "import json, os, sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps({"
        "'QEXP_TASK_ID': os.environ.get('QEXP_TASK_ID'), "
        "'QEXP_GROUP_NAME': os.environ.get('QEXP_GROUP_NAME'), "
        "'QEXP_ATTEMPT_NUMBER': os.environ.get('QEXP_ATTEMPT_NUMBER'), "
        "'USER_KEY': os.environ.get('USER_KEY')"
        "}), encoding='utf-8')"
    )
    stale_base = {
        **os.environ,
        "QEXP_TASK_ID": "stale-task",
        "QEXP_GROUP_NAME": "stale-group",
        "QEXP_ATTEMPT_NUMBER": "99",
    }

    cases = (
        ("ungrouped", None, 1, None),
        ("grouped", GroupName("sweep-alpha"), 1, None),
        ("retry", GroupName("sweep-alpha"), 2, _test_guardian_builder),
    )
    for label, group_name, attempt_number, builder in cases:
        case_root = tmp_path / label
        case_root.mkdir()
        dump_path = case_root / "env.json"
        attempt_id = AttemptId(_TASK_ID, attempt_number)
        seed = RunnerClaimantSeed(
            runtime_id=_RUNTIME_A,
            project_id=_PROJECT_ID,
            binding_gen=Incarnation("inc-1"),
            acquisition_id=AcquisitionId(f"acq-{label}"),
            task_id=_TASK_ID,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            fencing_token=FencingToken(7 + attempt_number),
            launch_id=_LAUNCH_ID,
        )
        payload = LaunchExecutionPayload(
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            acquisition_id=seed.acquisition_id,
            fencing_token=seed.fencing_token,
            launch_id=_LAUNCH_ID,
            machine_name=_MACHINE_NAME,
            group_name=group_name,
            command=(sys.executable, "-c", dump_script, str(dump_path)),
            working_directory=str(case_root),
            assigned_gpus=(),
            is_cpu_only=True,
            submission_op_id=_OP_ID,
            shared_log_path=case_root / "logs" / f"attempt-{attempt_number}.log",
        )
        gate = _FakeGatePort(
            result_factory=lambda claimant, p=payload: ConsumeLaunchResult(
                status=ConsumeLaunchStatus.FIRST_GRANTED,
                claimant=claimant,
                payload=p,
                winner_proof=_winner_proof(),
            ),
            task_env_doc=_make_task_env_doc(explicit_env={"USER_KEY": label}),
        )
        outcome = run_attempt(
            machine_root=case_root,
            seed=seed,
            gate_port=gate,
            runner_nonce=_NONCE_1,
            guardian_command_builder=builder,
            base_env=stale_base,
        )
        assert outcome.status == "completed" and outcome.exit_code == 0, label
        observed = json.loads(dump_path.read_text(encoding="utf-8"))
        assert observed == {
            "QEXP_TASK_ID": _TASK_ID.value,
            "QEXP_GROUP_NAME": "" if group_name is None else group_name.value,
            "QEXP_ATTEMPT_NUMBER": str(attempt_number),
            "USER_KEY": label,
        }


@pytest.mark.parametrize(
    ("mode", "extra_forbidden"),
    [
        ("guardian", ("evidence", "launch_gate", "runner_port", "runner")),
        ("runner", ()),
        ("facade_lazy", ("guardian", "runner", "evidence", "launch_gate", "env")),
        ("facade_access", ()),
    ],
)
def test_fresh_python_I_import_isolation_loads_zero_machine_modules(
    mode: str,
    extra_forbidden: tuple[str, ...],
) -> None:
    imports_by_mode = {
        "guardian": "import qqtools.plugins.qexp.execution.guardian",
        "runner": "import qqtools.plugins.qexp.execution.runner",
        "facade_lazy": "from qqtools.plugins.qexp import execution",
        "facade_access": (
            "from qqtools.plugins.qexp import execution; "
            "assert execution.EX_CONFIG == 78; "
            "assert callable(execution.run_guardian); "
            "assert callable(execution.run_attempt)"
        ),
    }
    script = f"""
import sys
sys.path.insert(0, sys.argv[1])
{imports_by_mode[mode]}

base_forbidden = ("machine", "project", "isolation", "projections", "agent", "app")
extra_forbidden = {extra_forbidden!r}
forbidden = sorted(
    name
    for name in sys.modules
    if any(
        name == f"qqtools.plugins.qexp.{{sub}}" or name.startswith(f"qqtools.plugins.qexp.{{sub}}.")
        for sub in base_forbidden
    )
    or any(
        name == f"qqtools.plugins.qexp.execution.{{sub}}"
        for sub in extra_forbidden
    )
    or name == "qqtools.plugins.qexp_v2"
    or name.startswith("qqtools.plugins.qexp_v2.")
)
assert forbidden == [], f"forbidden modules loaded for {mode}: {{forbidden}}"
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, str(SRC_ROOT)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
