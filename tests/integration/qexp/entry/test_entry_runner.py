"""Integration tests for ``qexp_v2.entry.runner`` and ``--guardian`` short-path.

Verifies fresh ``python -I`` import isolation for both ``--guardian`` and normal
runner modes, real end-to-end ``ProjectStore`` -> ``ProjectRunnerLaunchGatePort``
-> ``run_attempt`` -> ``entry.runner --guardian`` -> child execution, progress
mailbox env preparation without ``mkdir``, and fail-closed ``EX_CONFIG(78)``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.entry.runner import ProjectRunnerLaunchGatePort, build_guardian_argv, build_runner_argv
from qqtools.plugins.qexp.entry.runner import main as runner_main
from qqtools.plugins.qexp.execution.evidence import (
    attempt_evidence_dir,
    progress_mailbox_path,
    read_exit,
    read_launch_intent,
    read_registration,
)
from qqtools.plugins.qexp.execution.guardian import EX_CONFIG
from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts
from qqtools.plugins.qexp.execution.runner_port import LaunchExecutionPayload
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    ClockObservation,
    ClockProviderKind,
    ConsumeLaunchStatus,
    Digest,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Incarnation,
    Lane,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    RuntimeId,
    TaskEnvSpec,
    TaskId,
    TaskPlacement,
    TxId,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.config import ProgressPolicy
from qqtools.plugins.qexp.project.execution_claim import (
    AuthorizeLaunchRequest,
    CloseUnconsumedLaunchRequest,
    CommitClaimRequest,
)
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.storage.errors import (
    IoBoundaryViolationError,
    LockFileReplacedError,
    LockOrderViolationError,
    MutationFenceError,
    ReadOnlyViolationError,
    StrictJsonError,
    SymlinkRejectedError,
)
from qqtools.plugins.qexp.storage.store import DurableStore

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_RUNTIME_ID = RuntimeId("a" * 64)
_PROJECT_ID = ProjectId("proj-entry-runner")
_MACHINE = MachineName("cpu-node-1")
_BINDING_GEN = Incarnation("bind-gen-0001")
_FORBIDDEN_COMMON = ("app", "agent", "machine", "projections", "isolation")


def _clock_obs(suffix: str = "") -> ClockObservation:
    _host_id, boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    obs_id = f"obs-entry-runner-{suffix}" if suffix else "obs-entry-runner"
    return ClockObservation(
        observation_id=obs_id,
        provider=ClockProviderKind.CHRONY,
        observed_at=datetime.now(timezone.utc),
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _cli_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)


def _agent_actor() -> VerifiedActor:
    return VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        executor_epoch=Epoch(1),
        registration_generation=_BINDING_GEN,
    )


def _setup_authorized_task(
    tmp_path: Path,
    *,
    command: tuple[str, ...],
    env: TaskEnvSpec | None = TaskEnvSpec(inherit_mode="none", explicit_env={"FOO": "bar"}),
    progress_policy: ProgressPolicy | None = None,
    idempotency_key: str = "entry-runner-sub-1",
    acq_id: AcquisitionId | None = None,
    launch_id: LaunchId | None = None,
) -> dict[str, Any]:
    shared_root = tmp_path / "shared"
    runtime_root = tmp_path / "runtime"
    workdir = tmp_path / "work"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    host_id, boot_id, pid_ns, pid, ticks = current_process_identity_parts()
    store = ProjectStore(shared_root, storage=DurableStore())
    cli_actor = _cli_actor()
    agent_actor = _agent_actor()

    store.initialize_project(actor=cli_actor, project_id=_PROJECT_ID)
    if progress_policy is not None:
        store.save_progress_policy(progress_policy, actor=cli_actor)

    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            shared_root=shared_root,
            host_id=host_id,
            registration_generation=_BINDING_GEN,
        ),
        actor=cli_actor,
    )

    prepared = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=command,
                    working_directory=str(workdir),
                    lane=Lane.CPU,
                    requested_cpus=1,
                    env=env,
                    placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
                ),
            ),
            idempotency_key=idempotency_key,
        ),
        actor=cli_actor,
    )
    submitted = store.continue_submission(
        prepared.operation_id,
        ExpectedRevision(prepared.prepared_rev),
        actor=cli_actor,
    )
    task_id = submitted.task_ids[0]
    effective_acq = AcquisitionId("acq-entry-1") if acq_id is None else acq_id
    effective_launch = LaunchId("l" * 32) if launch_id is None else launch_id
    obs = _clock_obs()

    claim = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=TxId("tx-claim-entry-1"),
            machine_name=_MACHINE,
            acquisition_id=effective_acq,
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=TxId("tx-auth-entry-1"),
            attempt_id=claim.active_claim.attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            machine_name=_MACHINE,
            acquisition_id=effective_acq,
            launch_id=effective_launch,
            caller_clock=obs,
        ),
        actor=agent_actor,
    )
    assert auth.status == "authorized"
    return {
        "shared_root": shared_root,
        "runtime_root": runtime_root,
        "workdir": workdir,
        "store": store,
        "task_id": task_id,
        "attempt_id": claim.active_claim.attempt_id,
        "attempt_number": claim.active_claim.attempt_number,
        "fencing_token": claim.active_claim.fencing_token,
        "acquisition_id": effective_acq,
        "launch_id": effective_launch,
        "submission_op_id": prepared.operation_id,
        "host_id": host_id,
        "boot_id": boot_id,
        "pid_ns": pid_ns,
        "pid": pid,
        "ticks": ticks,
    }


def _find_forbidden_modules(module_names: list[str], prefixes: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for name in module_names:
        if name == "rich" or name.startswith("rich."):
            found.append(name)
        elif name == "qqtools.plugins.qexp_v2" or name.startswith("qqtools.plugins.qexp_v2."):
            found.append(name)
        else:
            for prefix in prefixes:
                full = f"qqtools.plugins.qexp.{prefix}"
                if name == full or name.startswith(f"{full}."):
                    found.append(name)
                    break
    return sorted(set(found))


def test_guardian_argv_normal_execution_and_fail_closed(tmp_path: Path) -> None:
    fail_argv = build_guardian_argv((), os.getpid(), fail_closed_reason="bad-env-value")
    fail_proc = subprocess.run(fail_argv, capture_output=True, text=True, check=False, timeout=30)
    assert fail_proc.returncode == EX_CONFIG
    assert "fail-closed: bad-env-value" in fail_proc.stderr

    out_file = tmp_path / "guardian_out.txt"
    child_code = "import sys; from pathlib import Path; Path(sys.argv[1]).write_text(sys.argv[2], encoding='utf-8')"
    child_cmd = (sys.executable, "-c", child_code, str(out_file), "--guardian")
    ok_argv = build_guardian_argv(child_cmd, os.getpid())
    ok_proc = subprocess.run(ok_argv, capture_output=True, text=True, check=False, timeout=30)
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert out_file.read_text(encoding="utf-8") == "--guardian"


def test_end_to_end_runner_subprocess_env_progress_and_module_isolation(tmp_path: Path) -> None:
    dump_path = tmp_path / "child_env.json"
    child_code = (
        "import json, os, sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps({"
        "'FOO': os.environ.get('FOO'), "
        "'QEXP_PROGRESS_PATH': os.environ.get('QEXP_PROGRESS_PATH'), "
        "'QEXP_PROGRESS_INTERVAL_SECONDS': os.environ.get('QEXP_PROGRESS_INTERVAL_SECONDS'), "
        "'QEXP_PROGRESS_DETAIL': os.environ.get('QEXP_PROGRESS_DETAIL'), "
        "'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')"
        "}), encoding='utf-8')"
    )
    ctx = _setup_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", child_code, str(dump_path)),
        env=TaskEnvSpec(inherit_mode="none", explicit_env={"FOO": "bar"}),
        progress_policy=ProgressPolicy(enabled=True, sample_interval_seconds=2.5, live_progress_mode="auto"),
    )

    # Probe build_runner_argv matches normal execution contract and keeps sys.modules clean.
    runner_argv = build_runner_argv(
        shared_root=ctx["shared_root"],
        runtime_root=ctx["runtime_root"],
        runtime_id=_RUNTIME_ID.value,
        project_id=_PROJECT_ID.value,
        binding_gen=_BINDING_GEN.value,
        acquisition_id=ctx["acquisition_id"].value,
        task_id=ctx["task_id"].value,
        attempt_id=ctx["attempt_id"].value,
        attempt_number=ctx["attempt_number"],
        fencing_token=ctx["fencing_token"].value,
        launch_id=ctx["launch_id"].value,
    )
    # Run normal entrypoint in fresh python -I so we capture both exit code and loaded modules.
    forwarded = runner_argv[4:]
    probe_script = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "from qqtools.plugins.qexp.entry.runner import main; "
        "rc = main(sys.argv[2:]); "
        "print(json.dumps({'rc': rc, 'modules': sorted(sys.modules)}))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe_script, str(SRC_ROOT), *forwarded],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    result = json.loads(proc.stdout)
    assert result["rc"] == 0, proc.stderr
    assert _find_forbidden_modules(result["modules"], _FORBIDDEN_COMMON) == []

    child_env = json.loads(dump_path.read_text(encoding="utf-8"))
    expected_mailbox = str(progress_mailbox_path(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"]))
    assert child_env["FOO"] == "bar"
    assert child_env["QEXP_PROGRESS_PATH"] == expected_mailbox
    assert child_env["QEXP_PROGRESS_INTERVAL_SECONDS"] == "2.5"
    assert child_env["QEXP_PROGRESS_DETAIL"] == "0"
    assert child_env["CUDA_VISIBLE_DEVICES"] == ""

    intent = read_launch_intent(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])
    reg = read_registration(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])
    exit_rec = read_exit(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])
    assert intent is not None
    assert reg is not None
    assert exit_rec is not None
    assert exit_rec.observed_exit_code == 0
    assert exit_rec.signal is None


def test_prepare_progress_env_never_mkdirs_and_respects_disabled_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _setup_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", "pass"),
        env=None,
        progress_policy=ProgressPolicy(enabled=True, sample_interval_seconds=1.5, live_progress_mode="auto"),
    )
    port = ProjectRunnerLaunchGatePort(
        shared_root=ctx["shared_root"],
        runtime_root=ctx["runtime_root"],
        store=ctx["store"],
    )
    payload = LaunchExecutionPayload(
        project_id=_PROJECT_ID,
        task_id=ctx["task_id"],
        attempt_id=ctx["attempt_id"],
        attempt_number=ctx["attempt_number"],
        acquisition_id=ctx["acquisition_id"],
        fencing_token=ctx["fencing_token"],
        launch_id=ctx["launch_id"],
        machine_name=_MACHINE,
        group_name=None,
        command=(sys.executable, "-c", "pass"),
        working_directory=str(ctx["workdir"]),
        assigned_gpus=(),
        is_cpu_only=True,
        submission_op_id=ctx["submission_op_id"],
        shared_log_path=ctx["shared_root"] / "logs" / ctx["task_id"].value / f"{ctx['attempt_id'].value}.log",
    )

    ev_dir = attempt_evidence_dir(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])
    ev_dir.parent.mkdir(parents=True, exist_ok=True)
    target_dir = tmp_path / "symlink-target"
    target_dir.mkdir()

    def _forbid_mkdir(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("prepare_progress_env must never call mkdir")

    monkeypatch.setattr(Path, "mkdir", _forbid_mkdir)
    monkeypatch.setattr(os, "mkdir", _forbid_mkdir)
    monkeypatch.setattr(os, "makedirs", _forbid_mkdir)

    assert not ev_dir.exists()
    assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None
    assert not ev_dir.exists()

    # Symlinked evidence dir must also return None without creating anything.
    os.symlink(target_dir, ev_dir)
    assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None
    ev_dir.unlink()

    # Real non-symlink directory yields mailbox path + interval + frozen detail flag.
    os.rename(target_dir, ev_dir)
    assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) == {
        "QEXP_PROGRESS_PATH": str(progress_mailbox_path(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])),
        "QEXP_PROGRESS_INTERVAL_SECONDS": "1.5",
        "QEXP_PROGRESS_DETAIL": "0",
    }

    # Disabled policy returns None even when evidence dir exists.
    ctx["store"].save_progress_policy(
        ProgressPolicy(enabled=False, sample_interval_seconds=1.5, live_progress_mode="auto"),
        actor=_cli_actor(),
    )
    assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None

    ctx["store"].save_progress_policy(
        ProgressPolicy(enabled=True, sample_interval_seconds=1.5, live_progress_mode="disabled"),
        actor=_cli_actor(),
    )
    assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None


def test_load_task_env_none_error_translation_and_guard_propagation(tmp_path: Path) -> None:
    ctx = _setup_authorized_task(tmp_path, command=(sys.executable, "-c", "pass"), env=None)
    port = ProjectRunnerLaunchGatePort(
        shared_root=ctx["shared_root"],
        runtime_root=ctx["runtime_root"],
        store=ctx["store"],
    )
    # SubmissionService persists default explicit_env={} spec when env=None; missing task returns None.
    assert port.load_task_env(TaskId("zzzzzzzzzzzz"), ctx["submission_op_id"]) is None

    class _ExplodingReader:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        def read_task_env(self, _task_id: TaskId, *, ensure_durable: bool = False) -> Any:
            del ensure_durable
            raise self._exc

    from qqtools.plugins.qexp.execution.errors import TaskEnvResolutionError

    for expected_err in (ValueError("corrupt-env"), StrictJsonError("syntax_error", "task_env")):
        bad_port = ProjectRunnerLaunchGatePort(
            shared_root=ctx["shared_root"],
            runtime_root=ctx["runtime_root"],
            store=ctx["store"],
            reader=_ExplodingReader(expected_err),
        )
        with pytest.raises(TaskEnvResolutionError):
            bad_port.load_task_env(ctx["task_id"], ctx["submission_op_id"])

    for guard_exc in (
        LockOrderViolationError("bad lock order"),
        LockFileReplacedError("lock file replaced"),
        IoBoundaryViolationError(tmp_path, "boundary"),
        ReadOnlyViolationError("read only"),
        MutationFenceError("fenced"),
    ):
        guard_port = ProjectRunnerLaunchGatePort(
            shared_root=ctx["shared_root"],
            runtime_root=ctx["runtime_root"],
            store=ctx["store"],
            reader=_ExplodingReader(guard_exc),
        )
        with pytest.raises(type(guard_exc)):
            guard_port.load_task_env(ctx["task_id"], ctx["submission_op_id"])


def test_consume_launch_statuses_and_symlink_log_rejection(tmp_path: Path) -> None:
    ctx = _setup_authorized_task(tmp_path, command=(sys.executable, "-c", "pass"))
    port = ProjectRunnerLaunchGatePort(
        shared_root=ctx["shared_root"],
        runtime_root=ctx["runtime_root"],
        store=ctx["store"],
    )

    def _claimant(task_id: TaskId, attempt_id: AttemptId, token: FencingToken, launch_id: LaunchId) -> LaunchClaimant:
        return LaunchClaimant(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=ctx["acquisition_id"],
            attempt_id=attempt_id,
            fencing_token=token,
            launch_id=launch_id,
            runner_nonce=Nonce("c" * 32),
            host_id=ctx["host_id"],
            boot_id=ctx["boot_id"],
            pid_ns=ctx["pid_ns"],
            wrapper_pid=ctx["pid"],
            wrapper_start_ticks=ctx["ticks"],
        )

    # UNKNOWN for missing task.
    unknown_tid = TaskId("111111111111")
    unknown_res = port.consume_launch(_claimant(unknown_tid, AttemptId(unknown_tid, 1), FencingToken(1), LaunchId("x")))
    assert unknown_res.status is ConsumeLaunchStatus.UNKNOWN

    # Poison shared attempt log with a symlink: FIRST_GRANTED rejects before launch.
    log_path = ctx["shared_root"] / "logs" / ctx["task_id"].value / f"{ctx['attempt_id'].value}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(tmp_path / "outside.log", log_path)
    c1 = _claimant(ctx["task_id"], ctx["attempt_id"], ctx["fencing_token"], ctx["launch_id"])
    with pytest.raises(SymlinkRejectedError):
        port.consume_launch(c1)

    # Second consume of same launch returns ALREADY_CONSUMED.
    already_res = port.consume_launch(c1)
    assert already_res.status is ConsumeLaunchStatus.ALREADY_CONSUMED
    assert already_res.claimant == c1

    # Closed unconsumed launch returns REVOKED.
    ctx2 = _setup_authorized_task(
        tmp_path / "revoked",
        command=(sys.executable, "-c", "pass"),
        idempotency_key="entry-runner-sub-revoked",
        acq_id=AcquisitionId("acq-entry-2"),
        launch_id=LaunchId("r" * 32),
    )
    closed = ctx2["store"].close_unconsumed_launch(
        CloseUnconsumedLaunchRequest(
            task_id=ctx2["task_id"],
            tx_id=TxId("tx-close-entry-2"),
            attempt_id=ctx2["attempt_id"],
            fencing_token=ctx2["fencing_token"],
            machine_name=_MACHINE,
            acquisition_id=ctx2["acquisition_id"],
            launch_id=ctx2["launch_id"],
        ),
        actor=_agent_actor(),
    )
    assert closed.status == "closed_unconsumed"
    port2 = ProjectRunnerLaunchGatePort(
        shared_root=ctx2["shared_root"],
        runtime_root=ctx2["runtime_root"],
        store=ctx2["store"],
    )
    c2 = LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=ctx2["acquisition_id"],
        attempt_id=ctx2["attempt_id"],
        fencing_token=ctx2["fencing_token"],
        launch_id=ctx2["launch_id"],
        runner_nonce=Nonce("d" * 32),
        host_id=ctx2["host_id"],
        boot_id=ctx2["boot_id"],
        pid_ns=ctx2["pid_ns"],
        wrapper_pid=ctx2["pid"],
        wrapper_start_ticks=ctx2["ticks"],
    )
    revoked_res = port2.consume_launch(c2)
    assert revoked_res.status is ConsumeLaunchStatus.REVOKED
    assert revoked_res.revocation_proof is not None


def test_prepare_progress_env_times_out_on_stalled_policy_read(tmp_path: Path) -> None:
    import threading

    ctx = _setup_authorized_task(tmp_path, command=(sys.executable, "-c", "pass"), env=None)
    ev_dir = attempt_evidence_dir(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])
    ev_dir.mkdir(parents=True, exist_ok=True)
    release = threading.Event()

    class _StalledReader:
        def read_progress_policy(self) -> Any:
            release.wait(timeout=5.0)
            return ProgressPolicy(enabled=True, sample_interval_seconds=1.0, live_progress_mode="auto")

    port = ProjectRunnerLaunchGatePort(
        shared_root=ctx["shared_root"],
        runtime_root=ctx["runtime_root"],
        store=ctx["store"],
        reader=_StalledReader(),
    )
    payload = LaunchExecutionPayload(
        project_id=_PROJECT_ID,
        task_id=ctx["task_id"],
        attempt_id=ctx["attempt_id"],
        attempt_number=ctx["attempt_number"],
        acquisition_id=ctx["acquisition_id"],
        fencing_token=ctx["fencing_token"],
        launch_id=ctx["launch_id"],
        machine_name=_MACHINE,
        group_name=None,
        command=(sys.executable, "-c", "pass"),
        working_directory=str(ctx["workdir"]),
        assigned_gpus=(),
        is_cpu_only=True,
        submission_op_id=ctx["submission_op_id"],
        shared_log_path=ctx["shared_root"] / "logs" / ctx["task_id"].value / f"{ctx['attempt_id'].value}.log",
    )
    try:
        start = time.monotonic()
        assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None
        elapsed = time.monotonic() - start
        assert elapsed < 0.5, f"prepare_progress_env stalled for {elapsed:.3f}s"
    finally:
        release.set()


def test_prepare_progress_env_rejects_symlinked_ancestors(tmp_path: Path) -> None:
    ctx = _setup_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", "pass"),
        env=None,
        progress_policy=ProgressPolicy(enabled=True, sample_interval_seconds=1.0, live_progress_mode="auto"),
    )
    real_target = tmp_path / "real-target"
    (real_target / _PROJECT_ID.value / ctx["attempt_id"].value).mkdir(parents=True, exist_ok=True)
    payload = LaunchExecutionPayload(
        project_id=_PROJECT_ID,
        task_id=ctx["task_id"],
        attempt_id=ctx["attempt_id"],
        attempt_number=ctx["attempt_number"],
        acquisition_id=ctx["acquisition_id"],
        fencing_token=ctx["fencing_token"],
        launch_id=ctx["launch_id"],
        machine_name=_MACHINE,
        group_name=None,
        command=(sys.executable, "-c", "pass"),
        working_directory=str(ctx["workdir"]),
        assigned_gpus=(),
        is_cpu_only=True,
        submission_op_id=ctx["submission_op_id"],
        shared_log_path=ctx["shared_root"] / "logs" / ctx["task_id"].value / f"{ctx['attempt_id'].value}.log",
    )

    # 1. Symlinked evidence/ directory.
    ev_root = ctx["runtime_root"] / "evidence"
    os.symlink(real_target, ev_root)
    port = ProjectRunnerLaunchGatePort(
        shared_root=ctx["shared_root"], runtime_root=ctx["runtime_root"], store=ctx["store"]
    )
    assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None
    ev_root.unlink()

    # 2. Symlinked evidence/<project_id>/ directory.
    ev_root.mkdir(parents=True, exist_ok=True)
    proj_ev = ev_root / _PROJECT_ID.value
    os.symlink(real_target / _PROJECT_ID.value, proj_ev)
    assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None
    proj_ev.unlink()

    # 3. Symlinked runtime_root itself.
    link_rt = tmp_path / "runtime-link"
    os.symlink(ctx["runtime_root"], link_rt)
    attempt_evidence_dir(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"]).mkdir(parents=True, exist_ok=True)
    link_port = ProjectRunnerLaunchGatePort(shared_root=ctx["shared_root"], runtime_root=link_rt, store=ctx["store"])
    assert link_port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None


def test_runner_relative_runtime_root_with_distinct_workdir_emits_abs_progress_path(tmp_path: Path) -> None:
    dump_path = tmp_path / "rel_child_env.json"
    other_workdir = tmp_path / "other_workdir"
    other_workdir.mkdir(parents=True, exist_ok=True)
    child_code = (
        "import json, os, sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps({"
        "'cwd': os.getcwd(), "
        "'QEXP_PROGRESS_PATH': os.environ.get('QEXP_PROGRESS_PATH')"
        "}), encoding='utf-8')"
    )
    ctx = _setup_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", child_code, str(dump_path)),
        env=None,
        progress_policy=ProgressPolicy(enabled=True, sample_interval_seconds=2.0, live_progress_mode="auto"),
        idempotency_key="entry-runner-rel-rt",
    )
    argv = build_runner_argv(
        shared_root=ctx["shared_root"],
        runtime_root="runtime",
        runtime_id=_RUNTIME_ID.value,
        project_id=_PROJECT_ID.value,
        binding_gen=_BINDING_GEN.value,
        acquisition_id=ctx["acquisition_id"].value,
        task_id=ctx["task_id"].value,
        attempt_id=ctx["attempt_id"].value,
        attempt_number=ctx["attempt_number"],
        fencing_token=ctx["fencing_token"].value,
        launch_id=ctx["launch_id"].value,
        working_directory=other_workdir,
    )
    proc = subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True, check=False, timeout=30)
    assert proc.returncode == 0, proc.stderr
    observed = json.loads(dump_path.read_text(encoding="utf-8"))
    expected = str(progress_mailbox_path(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"]))
    assert observed["cwd"] == str(other_workdir)
    assert Path(observed["QEXP_PROGRESS_PATH"]).is_absolute()
    assert observed["QEXP_PROGRESS_PATH"] == expected
    exit_rec = read_exit(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])
    assert exit_rec is not None and exit_rec.observed_exit_code == 0


def test_prepare_progress_env_stalled_lstat_times_out_and_unexpected_error_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    ctx = _setup_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", "pass"),
        env=None,
        progress_policy=ProgressPolicy(enabled=True, sample_interval_seconds=1.0, live_progress_mode="auto"),
    )
    ev_dir = attempt_evidence_dir(ctx["runtime_root"], _PROJECT_ID, ctx["attempt_id"])
    ev_dir.mkdir(parents=True, exist_ok=True)
    payload = LaunchExecutionPayload(
        project_id=_PROJECT_ID,
        task_id=ctx["task_id"],
        attempt_id=ctx["attempt_id"],
        attempt_number=ctx["attempt_number"],
        acquisition_id=ctx["acquisition_id"],
        fencing_token=ctx["fencing_token"],
        launch_id=ctx["launch_id"],
        machine_name=_MACHINE,
        group_name=None,
        command=(sys.executable, "-c", "pass"),
        working_directory=str(ctx["workdir"]),
        assigned_gpus=(),
        is_cpu_only=True,
        submission_op_id=ctx["submission_op_id"],
        shared_log_path=ctx["shared_root"] / "logs" / ctx["task_id"].value / f"{ctx['attempt_id'].value}.log",
    )
    port = ProjectRunnerLaunchGatePort(
        shared_root=ctx["shared_root"], runtime_root=ctx["runtime_root"], store=ctx["store"]
    )

    # (a) Stalled os.lstat on evidence/ must return None within the unified 100 ms budget.
    real_lstat = os.lstat
    release = threading.Event()
    ev_root_str = os.fspath(ctx["runtime_root"] / "evidence")

    def _stalling_lstat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if os.fspath(path) == ev_root_str:
            release.wait(timeout=5.0)
        return real_lstat(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(os, "lstat", _stalling_lstat)
        try:
            start = time.monotonic()
            assert port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"]) is None
            elapsed = time.monotonic() - start
            assert elapsed < 0.5, f"prepare_progress_env stalled on lstat for {elapsed:.3f}s"
        finally:
            release.set()

    # (b) Unexpected exceptions (e.g. AssertionError, RuntimeError) and LockFileReplacedError propagate uncaught.
    class _RaisingReader:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        def read_progress_policy(self) -> Any:
            raise self._exc

    for exc in (AssertionError("boom"), RuntimeError("unexpected"), LockFileReplacedError("replaced")):
        bad_port = ProjectRunnerLaunchGatePort(
            shared_root=ctx["shared_root"],
            runtime_root=ctx["runtime_root"],
            store=ctx["store"],
            reader=_RaisingReader(exc),
        )
        with pytest.raises(type(exc)):
            bad_port.prepare_progress_env(payload, wrapper_start_ticks=ctx["ticks"])


def test_entry_runner_main_and_no_hardcoded_package_prefix() -> None:
    import ast

    runner_path = SRC_ROOT / "qqtools" / "plugins" / "qexp" / "entry" / "runner.py"
    source = runner_path.read_text(encoding="utf-8")
    assert "qqtools.plugins.qexp" not in source
    tree = ast.parse(source, filename=str(runner_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"mkdir", "makedirs"}
        elif isinstance(node, ast.Name):
            assert node.id not in {"mkdir", "makedirs"}
    assert callable(runner_main)


def _launch_task_through_runner(
    *,
    store: ProjectStore,
    shared_root: Path,
    runtime_root: Path,
    task_id: TaskId,
    acq_id: AcquisitionId,
    launch_id: LaunchId,
    executing_machine: MachineName,
    executing_runtime_id: RuntimeId,
    executing_binding_gen: Incarnation,
    base_env: dict[str, str],
    tx_suffix: str,
) -> tuple[AttemptId, int]:
    from qqtools.plugins.qexp.execution.runner import run_attempt
    from qqtools.plugins.qexp.execution.runner_port import RunnerClaimantSeed

    agent_actor = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=executing_machine,
        runtime_id=executing_runtime_id,
        executor_epoch=Epoch(1),
        registration_generation=executing_binding_gen,
    )
    obs = _clock_obs(tx_suffix)
    claim = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=TxId(f"tx-claim-{tx_suffix}"),
            machine_name=executing_machine,
            acquisition_id=acq_id,
            assigned_gpus=(),
            assigned_cpus=1,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
        ),
        actor=agent_actor,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    attempt_id = claim.active_claim.attempt_id
    auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=TxId(f"tx-auth-{tx_suffix}"),
            attempt_id=attempt_id,
            fencing_token=claim.active_claim.fencing_token,
            machine_name=executing_machine,
            acquisition_id=acq_id,
            launch_id=launch_id,
            caller_clock=obs,
        ),
        actor=agent_actor,
    )
    assert auth.status == "authorized"
    attempt_evidence_dir(runtime_root, _PROJECT_ID, attempt_id).mkdir(parents=True, exist_ok=True)
    seed = RunnerClaimantSeed(
        runtime_id=executing_runtime_id,
        project_id=_PROJECT_ID,
        binding_gen=executing_binding_gen,
        acquisition_id=acq_id,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=claim.active_claim.attempt_number,
        fencing_token=claim.active_claim.fencing_token,
        launch_id=launch_id,
    )
    port = ProjectRunnerLaunchGatePort(
        shared_root=shared_root,
        runtime_root=runtime_root,
        machine_name=executing_machine,
        store=store,
    )
    outcome = run_attempt(
        machine_root=runtime_root,
        seed=seed,
        gate_port=port,
        guardian_command_builder=build_guardian_argv,
        base_env=base_env,
    )
    return attempt_id, outcome.exit_code


def test_end_to_end_submit_capture_modes_and_frozen_live_progress_detail(tmp_path: Path) -> None:
    import io

    from qqtools.plugins.qexp.app.commands.submission import submit_tasks
    from qqtools.plugins.qexp.project.group_cell import GroupObservationPolicy
    from qqtools.plugins.qexp.project.task_env import capture_submission_env

    shared_root = tmp_path / "shared"
    runtime_root = tmp_path / "runtime"
    workdir = tmp_path / "work"
    for p in (shared_root, runtime_root, workdir):
        p.mkdir(parents=True, exist_ok=True)

    submitter_rid = RuntimeId("a" * 64)
    remote_machine = MachineName("cpu-node-2")
    remote_rid = RuntimeId("b" * 64)
    remote_binding_gen = Incarnation("bind-gen-0002")
    host_id, _boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    store = ProjectStore(shared_root, storage=DurableStore())
    cli_actor = _cli_actor()
    store.initialize_project(actor=cli_actor, project_id=_PROJECT_ID)
    store.save_progress_policy(
        ProgressPolicy(enabled=True, sample_interval_seconds=1.5, live_progress_mode="auto"),
        actor=cli_actor,
    )
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=submitter_rid,
            shared_root=shared_root,
            host_id=host_id,
            registration_generation=_BINDING_GEN,
        ),
        actor=cli_actor,
    )
    store.register_machine(
        RegisterMachineRequest(
            machine_name=remote_machine,
            runtime_id=remote_rid,
            shared_root=shared_root,
            host_id=host_id,
            registration_generation=remote_binding_gen,
        ),
        actor=cli_actor,
    )

    submit_shell = {
        "PATH": "/submit/bin:" + os.environ.get("PATH", "/usr/bin"),
        "CONDA_DEFAULT_ENV": "submit-conda",
        "HF_ENDPOINT": "https://submit.hf.example",
        "WANDB_MODE": "offline",
        "HF_TOKEN": "hf_must_never_leak",
        "AWS_SECRET_ACCESS_KEY": "aws_must_never_leak",
    }
    agent_base_env = {
        "PATH": "/agent/bin:" + os.environ.get("PATH", "/usr/bin"),
        "CONDA_DEFAULT_ENV": "agent-conda",
        "CUDA_HOME": "/agent/cuda",
        "OMP_NUM_THREADS": "16",
        "HF_ENDPOINT": "https://agent.hf.example",
        "WANDB_MODE": "online",
        "AGENT_ONLY_VAR": "keep-agent",
    }

    child_code = (
        "import json, os, sys; from pathlib import Path; "
        "keys = ['PATH', 'CONDA_DEFAULT_ENV', 'CUDA_HOME', 'OMP_NUM_THREADS', 'HF_ENDPOINT', "
        "'WANDB_MODE', 'AGENT_ONLY_VAR', 'EXPLICIT_KEY', 'HF_TOKEN', 'AWS_SECRET_ACCESS_KEY', "
        "'QEXP_PROGRESS_PATH', 'QEXP_PROGRESS_DETAIL']; "
        "Path(sys.argv[1]).write_text(json.dumps({k: os.environ.get(k) for k in keys}), encoding='utf-8')"
    )

    def _submit_and_run(
        name: str,
        *,
        inherit_mode: str,
        exec_machine: MachineName,
        exec_rid: RuntimeId,
        exec_binding: Incarnation,
        explicit_env: dict[str, str] | None = None,
        live_progress: bool | None = None,
        group_name: Any = None,
        capture: Any = None,
        mutate_group_after_submit: bool = False,
    ) -> dict[str, Any]:
        dump = tmp_path / f"env_{name}.json"
        req = SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=(sys.executable, "-c", child_code, str(dump)),
                    working_directory=str(workdir),
                    lane=Lane.CPU,
                    requested_cpus=1,
                    env=explicit_env,
                    inherit_mode=inherit_mode,  # type: ignore[arg-type]
                    placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(exec_machine,)),
                    live_progress=live_progress,
                ),
            ),
            target_group=group_name,
            idempotency_key=f"sub-p1b-{name}",
            env_capture=capture,
        )
        sub = submit_tasks(
            req,
            shared_root=shared_root,
            actor=cli_actor,
            activate=False,
            disclosure_stream=io.StringIO(),
            project_store=store,
        )
        assert sub.outcome == "committed"
        tid = TaskId(sub.task_ids[0])
        if mutate_group_after_submit and group_name is not None:
            store.update_group_config(
                group_name,
                observation_policy=GroupObservationPolicy(live_progress_mode="on", source="configured"),
                actor=cli_actor,
            )
        _aid, rc = _launch_task_through_runner(
            store=store,
            shared_root=shared_root,
            runtime_root=runtime_root,
            task_id=tid,
            acq_id=AcquisitionId(f"acq-{name}"),
            launch_id=LaunchId(f"lnch-{name}-0001"),
            executing_machine=exec_machine,
            executing_runtime_id=exec_rid,
            executing_binding_gen=exec_binding,
            base_env=agent_base_env,
            tx_suffix=name,
        )
        assert rc == 0
        return json.loads(dump.read_text(encoding="utf-8"))

    cap_auto = capture_submission_env(submit_shell, submitting_runtime_id=submitter_rid, inherit_mode="auto")

    # 1) Same-host auto: applies toolchain + portable, unsets absent curated keys, never leaks secrets.
    same_env = _submit_and_run(
        "same_auto",
        inherit_mode="auto",
        exec_machine=_MACHINE,
        exec_rid=submitter_rid,
        exec_binding=_BINDING_GEN,
        capture=cap_auto,
    )
    assert same_env["CONDA_DEFAULT_ENV"] == "submit-conda"
    assert same_env["PATH"].startswith("/submit/bin:")
    assert same_env["HF_ENDPOINT"] == "https://submit.hf.example"
    assert same_env["WANDB_MODE"] == "offline"
    assert same_env["CUDA_HOME"] is None  # unset in submitter -> popped on same-host auto
    assert same_env["OMP_NUM_THREADS"] is None  # unset in submitter -> popped on same-host auto
    assert same_env["AGENT_ONLY_VAR"] == "keep-agent"
    assert same_env["HF_TOKEN"] is None
    assert same_env["AWS_SECRET_ACCESS_KEY"] is None
    assert same_env["QEXP_PROGRESS_DETAIL"] == "0"

    # 2) Cross-host spillover auto: applies portable keys ONLY; keeps executing agent toolchain intact.
    cross_env = _submit_and_run(
        "cross_auto",
        inherit_mode="auto",
        exec_machine=remote_machine,
        exec_rid=remote_rid,
        exec_binding=remote_binding_gen,
        capture=cap_auto,
    )
    assert cross_env["HF_ENDPOINT"] == "https://submit.hf.example"
    assert cross_env["WANDB_MODE"] == "offline"
    assert cross_env["CONDA_DEFAULT_ENV"] == "agent-conda"
    assert cross_env["PATH"].startswith("/agent/bin:")
    assert cross_env["CUDA_HOME"] == "/agent/cuda"
    assert cross_env["OMP_NUM_THREADS"] == "16"

    # 3) --inherit-local-env (local) on cross-host spillover: applies submitter toolchain remotely.
    local_env = _submit_and_run(
        "cross_local",
        inherit_mode="local",
        exec_machine=remote_machine,
        exec_rid=remote_rid,
        exec_binding=remote_binding_gen,
        capture=cap_auto,
    )
    assert local_env["CONDA_DEFAULT_ENV"] == "submit-conda"
    assert local_env["PATH"].startswith("/submit/bin:")
    assert local_env["HF_ENDPOINT"] == "https://submit.hf.example"
    assert local_env["CUDA_HOME"] is None

    # 4) --no-inherit-env (none): skips submitter capture, agent base_env remains, explicit -e applies.
    none_env = _submit_and_run(
        "none_mode",
        inherit_mode="none",
        exec_machine=_MACHINE,
        exec_rid=submitter_rid,
        exec_binding=_BINDING_GEN,
        explicit_env={"EXPLICIT_KEY": "explicit-ok"},
        capture=cap_auto,
    )
    assert none_env["CONDA_DEFAULT_ENV"] == "agent-conda"
    assert none_env["HF_ENDPOINT"] == "https://agent.hf.example"
    assert none_env["CUDA_HOME"] == "/agent/cuda"
    assert none_env["EXPLICIT_KEY"] == "explicit-ok"

    # 5) Frozen per-Task live_progress -> QEXP_PROGRESS_DETAIL survives later Group policy changes.
    from qqtools.plugins.qexp.kernel import GroupName
    from qqtools.plugins.qexp.project.group_cell import GroupWorkerEntry

    grp = GroupName("detail-freeze-grp")
    store.create_group(
        grp,
        worker_set={
            _MACHINE.value: GroupWorkerEntry(
                state="active", scheduling_role="primary", gpu_limit_gpus=None, state_epoch=0
            )
        },
        actor=cli_actor,
    )  # defaults to off/false
    before_env = _submit_and_run(
        "grp_before_on",
        inherit_mode="none",
        exec_machine=_MACHINE,
        exec_rid=submitter_rid,
        exec_binding=_BINDING_GEN,
        live_progress=None,
        group_name=grp,
        mutate_group_after_submit=True,
    )
    assert before_env["QEXP_PROGRESS_PATH"] is not None
    assert before_env["QEXP_PROGRESS_DETAIL"] == "0"

    after_env = _submit_and_run(
        "grp_after_on",
        inherit_mode="none",
        exec_machine=_MACHINE,
        exec_rid=submitter_rid,
        exec_binding=_BINDING_GEN,
        live_progress=None,
        group_name=grp,
    )
    assert after_env["QEXP_PROGRESS_PATH"] is not None
    assert after_env["QEXP_PROGRESS_DETAIL"] == "1"

    # 6) QEXP_PROGRESS_DETAIL="0" preserves basic manual SDK progress.update() reports cleanly.
    sdk_script = (
        f"import sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "from qqtools.qexp import progress; "
        "assert progress.update(stage='train', current=3, total=10, unit='step', message='basic-ok', metrics={'loss': 0.5}); "
        "assert progress.flush(timeout=3.0)"
    )
    sdk_prep = store.prepare_submission(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=(sys.executable, "-I", "-c", sdk_script),
                    working_directory=str(workdir),
                    lane=Lane.CPU,
                    requested_cpus=1,
                    inherit_mode="none",
                    placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
                    live_progress=False,
                ),
            ),
            idempotency_key="sub-p1b-sdk-detail0",
        ),
        actor=cli_actor,
    )
    sdk_sub = store.continue_submission(sdk_prep.operation_id, ExpectedRevision(sdk_prep.prepared_rev), actor=cli_actor)
    sdk_aid, sdk_rc = _launch_task_through_runner(
        store=store,
        shared_root=shared_root,
        runtime_root=runtime_root,
        task_id=sdk_sub.task_ids[0],
        acq_id=AcquisitionId("acq-sdk-detail0"),
        launch_id=LaunchId("lnch-sdk-detail0-0001"),
        executing_machine=_MACHINE,
        executing_runtime_id=submitter_rid,
        executing_binding_gen=_BINDING_GEN,
        base_env=agent_base_env,
        tx_suffix="sdk-detail0",
    )
    assert sdk_rc == 0
    mb_path = progress_mailbox_path(runtime_root, _PROJECT_ID, sdk_aid)
    assert mb_path.is_file()
    mb_doc = json.loads(mb_path.read_text(encoding="utf-8"))
    assert mb_doc["activity"]["stage"] == "train"
    assert mb_doc["activity"]["message"] == "basic-ok"
    assert mb_doc.get("metrics") in (None, {})


def test_runner_load_task_env_rejects_tampered_persisted_env_digest_fail_closed(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.execution.errors import ExecutionReasonCode, TaskEnvResolutionError
    from qqtools.plugins.qexp.project.task_env import PersistedTaskEnv, capture_submission_env
    from qqtools.plugins.qexp.storage.codec import canonical_json_digest

    setup = _setup_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", "print('ok')"),
        env=TaskEnvSpec(inherit_mode="auto", explicit_env={"FOO": "bar"}),
        idempotency_key="entry-runner-tampered-digest",
    )
    shared_root: Path = setup["shared_root"]
    runtime_root: Path = setup["runtime_root"]
    store: ProjectStore = setup["store"]
    task_id: TaskId = setup["task_id"]
    submission_op_id = setup["submission_op_id"]

    # Locate the Task cell JSON file on disk, tamper with spec.env.env_digest, and recompute spec_digest
    # and cell payload_sha256 so the cell envelope itself loads while decode_task_env_record catches
    # the tampered env_digest fail-closed.
    task_dir = store.layout.task_dir(task_id)
    rev_files = sorted(task_dir.glob("v*.json"))
    assert rev_files
    cell_doc = json.loads(rev_files[-1].read_text(encoding="utf-8"))
    inline_spec = cell_doc["payload"]["spec_ref"]["inline_spec"]
    inline_spec["env"]["env_digest"] = "0" * 64
    cell_doc["payload"]["spec_ref"]["spec_digest"] = canonical_json_digest(inline_spec)
    cell_doc["cell"]["payload_sha256"] = canonical_json_digest(cell_doc["payload"])
    rev_files[-1].write_text(json.dumps(cell_doc), encoding="utf-8")

    port = ProjectRunnerLaunchGatePort(
        shared_root=shared_root,
        runtime_root=runtime_root,
        machine_name=_MACHINE,
        store=store,
    )
    with pytest.raises(TaskEnvResolutionError) as exc_info:
        port.load_task_env(task_id, submission_op_id)
    assert exc_info.value.code == ExecutionReasonCode.TASK_ENV_INVALID.value

    # Defense-in-depth: even if a reader returns a PersistedTaskEnv with mismatched env_digest directly,
    # load_task_env still rejects it fail-closed.
    cap = capture_submission_env({"PATH": "/opt/bin", "WANDB_MODE": "offline"}, submitting_runtime_id=_RUNTIME_ID)

    class _TamperedReader:
        def read_task_env_record(self, _tid: Any, *, ensure_durable: bool = False) -> PersistedTaskEnv:
            del ensure_durable
            return PersistedTaskEnv(
                spec=TaskEnvSpec(inherit_mode="auto", explicit_env={"FOO": "bar"}),
                capture=cap,
                env_digest=Digest("f" * 64),
            )

    port._reader = _TamperedReader()  # type: ignore[assignment]
    with pytest.raises(TaskEnvResolutionError) as exc_direct:
        port.load_task_env(task_id, submission_op_id)
    assert exc_direct.value.code == ExecutionReasonCode.TASK_ENV_INVALID.value


def test_entry_runner_reaps_sigkilled_pgid_orphans_under_external_subreaper(tmp_path: Path) -> None:
    """Real SIGKILL on guardian+child under an outer non-reaping subreaper must leave zero pgid zombies."""
    import signal

    from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, probe_process_group

    ready_flag = tmp_path / "child_ready.flag"
    grandchild_flag = tmp_path / "grandchild_ready.flag"
    grandchild_code = (
        "import signal, sys, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, lambda _s, _f: None)\n"
        "Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
        "while True:\n"
        "    time.sleep(0.1)\n"
    )
    child_code = (
        "import signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, lambda _s, _f: None)\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[3], sys.argv[2]])\n"
        "Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
        "while True:\n"
        "    time.sleep(0.1)\n"
    )
    setup = _setup_authorized_task(
        tmp_path,
        command=(sys.executable, "-c", child_code, str(ready_flag), str(grandchild_flag), grandchild_code),
        idempotency_key="entry-runner-sigkill-orphan-reap",
        acq_id=AcquisitionId("acq-entry-sigkill-reap"),
        launch_id=LaunchId("lnch-entry-sigkill-reap"),
    )
    runner_argv = build_runner_argv(
        shared_root=setup["shared_root"],
        runtime_root=setup["runtime_root"],
        runtime_id=_RUNTIME_ID.value,
        project_id=_PROJECT_ID.value,
        binding_gen=_BINDING_GEN.value,
        acquisition_id=setup["acquisition_id"].value,
        task_id=setup["task_id"].value,
        attempt_id=setup["attempt_id"].value,
        attempt_number=setup["attempt_number"],
        fencing_token=setup["fencing_token"].value,
        launch_id=setup["launch_id"].value,
        machine_name=_MACHINE.value,
        working_directory=setup["workdir"],
        src_root=SRC_ROOT,
    )

    # Spawn a real outer child-subreaper parent that ONLY waits on runner_proc (never waitpid(-1))
    # and stays alive until stdin closes. If runner failed to reap SIGKILLed guardian descendants,
    # the grandchild would reparent to this outer subreaper as a permanent zombie in pgid.
    outer_script = (
        "import json, subprocess, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from qqtools.plugins.qexp.storage.os_env import set_child_subreaper\n"
        "set_child_subreaper()\n"
        "runner_argv = json.loads(sys.argv[2])\n"
        "proc = subprocess.Popen(runner_argv, stdin=subprocess.DEVNULL)\n"
        "print(f'STARTED {proc.pid}', flush=True)\n"
        "rc = proc.wait()\n"
        "print(f'EXITED {rc}', flush=True)\n"
        "sys.stdin.read()\n"
    )
    outer = subprocess.Popen(
        [sys.executable, "-I", "-c", outer_script, str(SRC_ROOT), json.dumps(list(runner_argv))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    pgid: int | None = None
    try:
        assert outer.stdout is not None and outer.stdin is not None
        started_line = outer.stdout.readline().strip()
        assert started_line.startswith("STARTED "), f"unexpected outer start output: {started_line!r}"

        deadline = time.monotonic() + 15.0
        reg = None
        while time.monotonic() < deadline:
            if ready_flag.is_file() and grandchild_flag.is_file():
                reg = read_registration(setup["runtime_root"], _PROJECT_ID, setup["attempt_id"])
                if reg is not None:
                    break
            time.sleep(0.02)
        assert ready_flag.is_file(), "child never signaled ready"
        assert grandchild_flag.is_file(), "grandchild never signaled ready"
        assert reg is not None, "registration.json was not written"
        pgid = reg.process_identity.process_group_id

        # Kill guardian and child simultaneously with SIGKILL (guardian cannot run _drain_process_group).
        os.killpg(pgid, signal.SIGKILL)

        exited_line = outer.stdout.readline().strip()
        assert exited_line == f"EXITED {128 + int(signal.SIGKILL)}", f"unexpected runner exit: {exited_line!r}"

        # While the outer non-reaping subreaper is STILL alive, pgid must already be ABSENT (zero zombies).
        assert outer.poll() is None
        probe = probe_process_group(reg.process_identity)
        assert probe.verdict is ProbeVerdict.ABSENT, f"expected ABSENT after runner exit, got {probe!r}"

        ex = read_exit(setup["runtime_root"], _PROJECT_ID, setup["attempt_id"])
        assert ex is not None
        assert ex.signal == int(signal.SIGKILL)
        assert ex.observed_exit_code == 128 + int(signal.SIGKILL)
    finally:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if outer.stdin is not None and not outer.stdin.closed:
            outer.stdin.close()
        try:
            outer.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            outer.kill()
            outer.wait(timeout=5.0)
