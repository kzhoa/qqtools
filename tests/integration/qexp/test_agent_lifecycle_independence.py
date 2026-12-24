"""Real-process regression coverage for Format-7 agent lifecycle independence (LI-01..LI-08)."""

from __future__ import annotations

import io
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, machine, project, storage
from qqtools.plugins.qexp.app.commands import activation, submission, task_ops
from qqtools.plugins.qexp.entry import agent as entry_agent
from qqtools.plugins.qexp.entry.runner import ProjectRunnerLaunchGatePort, build_guardian_argv
from qqtools.plugins.qexp.execution.evidence import attempt_evidence_dir, read_exit
from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts
from qqtools.plugins.qexp.execution.runner import run_attempt
from qqtools.plugins.qexp.execution.runner_port import RunnerClaimantSeed
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS, MountQualificationRecord
from qqtools.plugins.qexp.project.execution_claim import AuthorizeLaunchRequest, CommitClaimRequest
from qqtools.plugins.qexp.project.execution_lifecycle import CommitTerminalRequest, ExpirePrelaunchRequest
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest
from qqtools.plugins.qexp.project.scope_fence import CommitScopeRebuildRequest
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

pytestmark = [pytest.mark.integration, pytest.mark.machine_lab]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SRC_ROOT = _REPO_ROOT / "src"
_CONVERGENCE_TIMEOUT_S = 20.0
_POLL_S = 0.03
_MACHINE = kernel.MachineName("gpu-1")
_NOW_UTC = "2026-12-22T12:00:00Z"


@pytest.fixture(autouse=True)
def _require_linux_host() -> None:
    if sys.platform != "linux":
        pytest.fail("LI-01..LI-08 unverified: qexp lifecycle requires a Linux host")


@pytest.fixture
def persistent_base() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="qexp-lifecycle-", dir="/tmp") as raw:
        yield Path(raw)


def _utc_now() -> str:
    return kernel.format_utc_seconds(datetime.now(timezone.utc))


def _cli_actor(machine_name: kernel.MachineName = _MACHINE) -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=machine_name)


def _clock_obs(obs_id: str) -> kernel.ClockObservation:
    _host_id, boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    return kernel.ClockObservation(
        observation_id=obs_id,
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=datetime.now(timezone.utc),
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=-0.002,
        upper_error_seconds=0.002,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.001,
    )


def _wait_until(predicate: Callable[[], bool], *, timeout: float = _CONVERGENCE_TIMEOUT_S, desc: str) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(_POLL_S)
    raise AssertionError(f"Timed out after {timeout:.1f}s waiting for: {desc}")


def _terminate_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


def _setup_world(
    base: Path,
    *,
    name: str = "world",
    agent_mode: str = "daemon",
    project_id_str: str = "proj-lifecycle",
    machine_name: kernel.MachineName = _MACHINE,
) -> dict[str, Any]:
    root = base / name
    shared_root = root / "project" / ".qexp"
    runtime_root = root / "runtime"
    workdir = root / "work"
    shared_root.mkdir(parents=True, exist_ok=True)
    runtime_root.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)

    paths = machine.MachinePaths.resolve(runtime_root, allow_volatile_for_test=False)
    paths.ensure_layout()
    ident = machine.MachineIdentity(paths).load_or_initialize(seed=f"seed-{name}", now_iso=_NOW_UTC)
    lc = machine.AgentLifecycleStore(paths)
    lc.initialize_fresh(runtime_id=ident.runtime_id, registry_revision=kernel.Revision(0), now_iso=_NOW_UTC)
    machine.MachineConfigStore(paths).save_config(
        machine.AgentConfig(
            schema_version=2,
            revision=kernel.Revision(1),
            machine_name=machine_name,
            agent_mode=agent_mode,  # type: ignore[arg-type]
            loop_interval_s=0.1,
            updated_at=_NOW_UTC,
        )
    )
    machine.CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1).set_cpu_lane_capacity(
        2,
        blocking=True,
    )

    project_id = kernel.ProjectId(project_id_str)
    reg_gen = kernel.Incarnation(f"inc-{name}-0001")
    durable = storage.DurableStore()
    store = project.ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=True)
    cli_actor = _cli_actor(machine_name)
    store.initialize_project(actor=cli_actor, project_id=project_id)
    cat_snap = store.reader.read_scope_fence(kernel.ScopeKey("ready:catalog"))
    assert cat_snap is not None
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(kernel.ScopeKey("ready:catalog"))),
    ):
        store.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=kernel.ScopeKey("ready:catalog"),
                expected_rev=kernel.ExpectedRevision(cat_snap.rev),
                tx_id=kernel.TxId(f"rebuild-cat-{secrets.token_hex(6)}"),
                covered_rev=cat_snap.rev.value + 1,
                domain_meta={"owner_keys_digest": storage.canonical_json_digest([])},
                updated_at=_NOW_UTC,
            ),
            actor=cli_actor,
        )
    store.write_mount_qualification(
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(shared_root),
            qualified_at=_NOW_UTC,
            endpoints=("node-a", "node-b"),
            report_digest=kernel.Digest("a" * 64),
            checks=tuple((check_name, True) for check_name in sorted(REQUIRED_CLASS_A_CHECKS)),
        ),
        actor=cli_actor,
    )
    host_id, _boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    store.register_machine(
        RegisterMachineRequest(
            machine_name=machine_name,
            runtime_id=ident.runtime_id,
            shared_root=shared_root,
            host_id=host_id,
            registration_generation=reg_gen,
        ),
        actor=cli_actor,
    )
    machine.ProjectRegistry(paths).upsert_binding(
        machine.ProjectBinding(
            project_id=project_id,
            shared_root=os.fspath(shared_root),
            machine_name=machine_name,
            enabled=True,
            binding_generation=reg_gen,
            runtime_id=ident.runtime_id,
            runtime_root=os.fspath(paths.root),
        )
    )
    return {
        "root": root,
        "shared_root": shared_root,
        "runtime_root": runtime_root,
        "workdir": workdir,
        "paths": paths,
        "ident": ident,
        "lifecycle": lc,
        "store": store,
        "project_id": project_id,
        "reg_gen": reg_gen,
        "machine_name": machine_name,
    }


def _submit_workload(
    world: dict[str, Any],
    *,
    marker: Path,
    should_wait: bool = True,
    exit_code: int = 0,
    task_name: str = "train-job",
    idem_key: str | None = None,
) -> kernel.TaskId:
    script = (
        "from pathlib import Path\n"
        "import os, time\n"
        f"p = Path({os.fspath(marker)!r})\n"
        "prev = int(p.read_text()) if p.exists() else 0\n"
        "p.write_text(str(prev + 1))\n"
        "p.with_suffix('.pid').write_text(str(os.getpid()))\n"
        "deadline = time.monotonic() + 45.0\n"
        f"while {should_wait!r} and not p.with_suffix('.finish').exists():\n"
        "    if time.monotonic() > deadline:\n"
        "        raise SystemExit(99)\n"
        "    time.sleep(0.02)\n"
        f"raise SystemExit({exit_code})\n"
    )
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=(sys.executable, "-c", script),
                working_directory=os.fspath(world["workdir"]),
                lane=kernel.Lane.CPU,
                requested_cpus=1,
                name=task_name,
                env=kernel.TaskEnvSpec(inherit_mode="local", explicit_env={}),
                placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(world["machine_name"],)),
            ),
        ),
        idempotency_key=idem_key or f"idem-{secrets.token_hex(6)}",
    )
    res = submission.submit_tasks(
        req,
        shared_root=world["shared_root"],
        runtime_root=world["runtime_root"],
        actor=_cli_actor(world["machine_name"]),
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    assert res.outcome == "committed" and len(res.task_ids) == 1
    return kernel.TaskId(res.task_ids[0])


def _spawn_agent(
    world: dict[str, Any],
    *,
    available_gpus: tuple[int, ...] = (),
    loop_interval_s: float = 0.1,
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.Popen[bytes], kernel.InstanceId, Path]:
    instance_id = kernel.InstanceId(secrets.token_hex(16))
    stderr_log = world["root"] / f"agent-{instance_id.value[:8]}.stderr"
    argv = entry_agent.build_agent_argv(
        world["runtime_root"],
        instance_id=instance_id,
        available_gpus=available_gpus,
        loop_interval_s=loop_interval_s,
    )
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.fspath(_SRC_ROOT) + (os.pathsep + existing_pp if existing_pp else "")
    if extra_env:
        env.update(extra_env)
    with stderr_log.open("wb") as err_fp:
        proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err_fp,
            close_fds=True,
            start_new_session=True,
            env=env,
        )
    return proc, instance_id, stderr_log


def _wait_agent_active(world: dict[str, Any], instance_id: kernel.InstanceId, proc: subprocess.Popen[bytes]) -> None:
    lc: machine.AgentLifecycleStore = world["lifecycle"]

    def _ready() -> bool:
        if proc.poll() is not None:
            raise AssertionError(f"Agent exited early with rc={proc.returncode}")
        rec = lc.read_lifecycle_readonly()
        return (
            rec is not None and rec.state == "ACTIVE" and rec.owner is not None and rec.owner.instance_id == instance_id
        )

    _wait_until(_ready, desc=f"agent {instance_id.value[:8]} ACTIVE")


def _stop_agent_clean(world: dict[str, Any], proc: subprocess.Popen[bytes]) -> None:
    res = activation.stop_local_agent(
        world["runtime_root"], timeout_seconds=10.0, allow_volatile_for_test=False, poll_interval_seconds=0.03
    )
    assert res.outcome in {"stopped", "already_stopped"}, f"stop_local_agent failed: {res}"
    proc.wait(timeout=5.0)


def _read_task(world: dict[str, Any], task_id: kernel.TaskId) -> project.TaskAggregate:
    task = world["store"].reader.read_task(task_id, ensure_durable=True)
    assert task is not None
    return task


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


# ---------------------------------------------------------------------------
# Representative Lifecycle Gate Cases (LI-01, LI-02, LI-04)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_sighup", [False, True], ids=["agent-stop", "sighup"])
def test_li01_training_remains_live_and_is_not_relaunched(persistent_base: Path, is_sighup: bool) -> None:
    world = _setup_world(persistent_base, name=f"li01-{'hup' if is_sighup else 'stop'}")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True)

    proc1, inst1, _log1 = _spawn_agent(world)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        workload_pid = int(marker.with_suffix(".pid").read_text().strip())
        assert int(marker.read_text().strip()) == 1

        if is_sighup:
            # Format-7 AgentDaemon handles SIGHUP non-fatally without disrupting live workloads.
            os.kill(proc1.pid, signal.SIGHUP)
            time.sleep(0.3)
            assert proc1.poll() is None, "Format-7 AgentDaemon handles SIGHUP non-fatally"
            assert _pid_alive(workload_pid)
            assert int(marker.read_text().strip()) == 1
        _stop_agent_clean(world, proc1)

        # Training process stays live while agent is stopped.
        assert _pid_alive(workload_pid)
        assert int(marker.read_text().strip()) == 1

        # Restart agent: adopts existing live runner without relaunching.
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        time.sleep(0.4)
        assert _pid_alive(workload_pid)
        assert int(marker.read_text().strip()) == 1

        # Release workload and confirm terminal completion.
        marker.with_suffix(".finish").write_text("go\n")
        _wait_until(lambda: _read_task(world, task_id).phase == "succeeded", desc="task succeeded after restart")
        assert int(marker.read_text().strip()) == 1
        _stop_agent_clean(world, proc2)
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


def test_li02_offline_completion_preserves_exit_results(persistent_base: Path) -> None:
    world = _setup_world(persistent_base, name="li02-offline-exit")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True, exit_code=0)

    proc1, inst1, _log1 = _spawn_agent(world)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        workload_pid = int(marker.with_suffix(".pid").read_text().strip())

        _stop_agent_clean(world, proc1)

        # Finish workload while agent is completely offline.
        marker.with_suffix(".finish").write_text("go\n")
        _wait_until(lambda: not _pid_alive(workload_pid), desc="workload exited offline")
        attempt_id = kernel.AttemptId(task_id=task_id, attempt_number=1)
        _wait_until(
            lambda: read_exit(world["runtime_root"], world["project_id"], attempt_id) is not None,
            desc="runner wrote exit.json offline",
        )

        # Restart agent and confirm it reconciles offline exit evidence cleanly.
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        _wait_until(lambda: _read_task(world, task_id).phase == "succeeded", desc="offline exit reconciled")
        assert int(marker.read_text().strip()) == 1
        _stop_agent_clean(world, proc2)
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


def test_li04_sigkill_agent_does_not_kill_runner(persistent_base: Path) -> None:
    world = _setup_world(persistent_base, name="li04-sigkill")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True)

    proc1, inst1, _log1 = _spawn_agent(world)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        workload_pid = int(marker.with_suffix(".pid").read_text().strip())

        # Hard SIGKILL the agent daemon.
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=5.0)
        time.sleep(0.3)

        # Runner and workload survive SIGKILL of agent.
        assert _pid_alive(workload_pid)
        assert int(marker.read_text().strip()) == 1

        # Restarted agent adopts and completes cleanly.
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        marker.with_suffix(".finish").write_text("go\n")
        _wait_until(lambda: _read_task(world, task_id).phase == "succeeded", desc="task succeeded after SIGKILL")
        assert int(marker.read_text().strip()) == 1
        _stop_agent_clean(world, proc2)
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


# ---------------------------------------------------------------------------
# Full Lifecycle Matrix Cases (LI-03, LI-05..LI-08, Idle Policy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_finished", [False, True])
def test_li03_real_peer_cannot_expire_durable_execution(persistent_base: Path, is_finished: bool) -> None:
    world = _setup_world(persistent_base, name=f"li03-{'fin' if is_finished else 'live'}")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True)

    proc1, inst1, _log1 = _spawn_agent(world)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        _wait_until(
            lambda: (
                (t := _read_task(world, task_id)).active_claim is not None
                and t.active_claim.authority_mode is kernel.AuthorityMode.HOLDER_BOUND
            ),
            desc="task promoted to HOLDER_BOUND",
        )
        _stop_agent_clean(world, proc1)

        if is_finished:
            marker.with_suffix(".finish").write_text("go\n")
            workload_pid = int(marker.with_suffix(".pid").read_text().strip())
            _wait_until(lambda: not _pid_alive(workload_pid), desc="workload exited before peer expire check")

        # Peer attempts to expire claim on a HOLDER_BOUND attempt: MUST be rejected!
        peer_actor = kernel.VerifiedActor.for_principal(
            kernel.PrincipalKind.LIVE_AGENT,
            machine_name=kernel.MachineName("peer-host"),
            runtime_id=kernel.RuntimeId("9" * 64),
            executor_epoch=kernel.Epoch(1),
            registration_generation=kernel.Incarnation("inc-peer-0001"),
        )
        task_snap = _read_task(world, task_id)
        assert task_snap.active_claim is not None
        with pytest.raises(kernel.ConflictError, match="holder_bound"):
            world["store"].expire_prelaunch_claim(
                ExpirePrelaunchRequest(
                    task_id=task_id,
                    attempt_id=task_snap.active_claim.attempt_id,
                    fencing_token=task_snap.active_claim.fencing_token,
                    tx_id=kernel.TxId("tx-peer-expire-attempt"),
                    expired_at=_utc_now(),
                ),
                reclaimer_clock=_clock_obs("obs-peer-li03"),
                actor=peer_actor,
            )
        after_peer = _read_task(world, task_id)
        assert after_peer.phase == "running"
        assert after_peer.active_claim is not None
        assert after_peer.active_claim.authority_mode is kernel.AuthorityMode.HOLDER_BOUND

        # Original agent restarts and settles cleanly.
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        marker.with_suffix(".finish").write_text("go\n")
        _wait_until(lambda: _read_task(world, task_id).phase == "succeeded", desc="original owner finished")
        _stop_agent_clean(world, proc2)
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


def test_li05_launch_boundary_has_no_duplicate_authorized_process(persistent_base: Path) -> None:
    """Real daemon crash at launch boundary + duplicate runner replay never spawns a second process."""
    world = _setup_world(persistent_base, name="li05-launch-once")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True)
    store: project.ProjectStore = world["store"]

    proc1, inst1, _log1 = _spawn_agent(world)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        _wait_until(
            lambda: (
                (t := _read_task(world, task_id)).current_attempt is not None
                and t.current_attempt.launch_id is not None
                and t.current_attempt.launch_consumed is True
            ),
            desc="launch authorized and consumed",
        )
        snap = _read_task(world, task_id)
        assert snap.active_claim is not None and snap.current_attempt is not None
        assert snap.current_attempt.launch_id is not None

        # Crash daemon immediately at the launch boundary with SIGKILL.
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=5.0)

        # Duplicate runner replay with identical launch_id MUST NOT spawn a second process!
        seed = RunnerClaimantSeed(
            runtime_id=world["ident"].runtime_id,
            project_id=world["project_id"],
            binding_gen=world["reg_gen"],
            acquisition_id=snap.active_claim.acquisition_id,
            task_id=task_id,
            attempt_id=snap.active_claim.attempt_id,
            attempt_number=snap.active_claim.attempt_number,
            fencing_token=snap.active_claim.fencing_token,
            launch_id=snap.current_attempt.launch_id,
        )
        gate_port = ProjectRunnerLaunchGatePort(
            shared_root=world["shared_root"],
            runtime_root=world["runtime_root"],
            machine_name=world["machine_name"],
            store=store,
        )
        replay = run_attempt(
            machine_root=world["runtime_root"],
            seed=seed,
            gate_port=gate_port,
            guardian_command_builder=build_guardian_argv,
        )
        assert replay.status != "completed"
        assert int(marker.read_text().strip()) == 1

        # Restart daemon: adopts existing attempt without launching a second process and settles cleanly.
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        marker.with_suffix(".finish").write_text("go\n")
        _wait_until(lambda: _read_task(world, task_id).phase == "succeeded", desc="adopted attempt succeeded")
        assert int(marker.read_text().strip()) == 1
        _stop_agent_clean(world, proc2)
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


@pytest.mark.parametrize(
    "cut",
    ["before_auth", "before_auth_valid_lease", "before_auth_expired_no_peer", "after_auth_before_local_intent"],
)
def test_li05_crash_before_and_after_authorization_recovers_without_stranding(persistent_base: Path, cut: str) -> None:
    """Deterministic crash cuts before AuthorizeLaunch (expired or valid lease) and after AuthorizeLaunch."""
    from datetime import timedelta

    world = _setup_world(persistent_base, name=f"li05-{cut}")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=False)

    class _FwdSink:
        def __init__(self) -> None:
            self._inner: Any = None

        def attach(self, inner: Any) -> None:
            self._inner = inner

        def on_committed_events(self, events: Any) -> None:
            if self._inner is not None:
                self._inner.on_committed_events(events)

    fwd = _FwdSink()
    store = project.ProjectStore(
        world["shared_root"], storage=storage.DurableStore(), require_class_a_for_multiwriter=True, projection_sink=fwd
    )
    fwd.attach(ProjectionSinkImpl(store, default_actor=_cli_actor(world["machine_name"])))
    ledger = machine.CapacityLedger(world["paths"], runtime_id=world["ident"].runtime_id, runtime_generation=1)
    past_utc = kernel.format_utc_seconds(datetime.now(timezone.utc) - timedelta(seconds=120))
    cut_tag = cut.replace("_", "")[:10]
    acq = kernel.AcquisitionId(f"acq-li05-{cut_tag}")
    claim_tx = kernel.TxId(f"tx-claim-{cut_tag}")
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=world["machine_name"],
        runtime_id=world["ident"].runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=world["reg_gen"],
    )
    local_caps = (
        kernel.PrincipalCapabilities.MUTATE_CAPACITY
        | kernel.PrincipalCapabilities.SPAWN_RUNNER
        | kernel.PrincipalCapabilities.SEND_SIGNAL
        | kernel.PrincipalCapabilities.CLEANUP_RECEIPT
        | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    )

    # 1) Create local responsibility (RESERVED -> MAY_HAVE_SENT -> AUTH_PENDING) + shared CommitClaim.
    ledger.run_cold_start_census(blocking=True)
    ledger.initialize_preemptible_lease_slot(capabilities=local_caps, blocking=True)
    reg_rev = machine.ProjectRegistry(world["paths"]).load_snapshot().revision
    res_out = ledger.reserve_provisional(
        machine.ProvisionalReserveRequest(
            project_id=world["project_id"],
            shared_root=world["shared_root"],
            machine_name=world["machine_name"],
            binding_generation=world["reg_gen"],
            task_id=task_id,
            group_name=None,
            lane=kernel.Lane.CPU,
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=reg_rev,
            acquisition_id=acq,
        ),
        capabilities=local_caps,
        blocking=True,
    )
    assert res_out.record is not None
    gate_out = ledger.commit_send_gate(
        acq,
        kernel.ExpectedRevision(kernel.Revision(res_out.record.rev)),
        capabilities=local_caps,
        tx_id=claim_tx,
        epoch=kernel.Epoch(1),
        request_id=kernel.RequestId(f"req-claim-{cut[:8]}"),
        blocking=True,
    )
    assert gate_out.record is not None
    claim_res = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=claim_tx,
            machine_name=world["machine_name"],
            acquisition_id=acq,
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs(f"obs-claim-{cut[:8]}"),
        ),
        actor=agent_actor,
    )
    assert claim_res.status == "committed" and claim_res.task is not None and claim_res.task.active_claim is not None
    att_id = claim_res.task.active_claim.attempt_id
    tok = claim_res.task.active_claim.fencing_token

    auth_pend = ledger.apply_transition(
        acq,
        kernel.ExpectedRevision(kernel.Revision(gate_out.record.rev)),
        machine.MarkClaimCommitted(
            attempt_id=att_id,
            attempt_number=1,
            fencing_token=tok,
            claim_tx_id=claim_tx,
        ),
        capabilities=local_caps,
        blocking=True,
    )
    assert auth_pend.record is not None and auth_pend.record.state is machine.LocalResponsibilityState.AUTH_PENDING

    if cut == "before_auth":
        # Crash BEFORE AuthorizeLaunch: prelaunch lease expires; restarted daemon retires stale AUTH_PENDING
        # and re-claims/runs the task cleanly with zero leaked capacity.
        peer_actor = kernel.VerifiedActor.for_principal(
            kernel.PrincipalKind.LIVE_AGENT,
            machine_name=kernel.MachineName("peer-reclaimer"),
            runtime_id=kernel.RuntimeId("8" * 64),
            executor_epoch=kernel.Epoch(1),
            registration_generation=kernel.Incarnation("inc-peer-reclaim"),
        )
        future_dt = datetime.now(timezone.utc) + timedelta(seconds=600)
        _host_id, boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
        future_clock = kernel.ClockObservation(
            observation_id="obs-reclaim-before-auth",
            provider=kernel.ClockProviderKind.CHRONY,
            observed_at=future_dt,
            monotonic_observed_at=time.monotonic(),
            boot_id=boot_id,
            lower_error_seconds=-0.002,
            upper_error_seconds=0.002,
            max_drift_rate=1e-6,
            provider_margin_seconds=0.001,
        )
        exp_res = store.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=task_id,
                attempt_id=att_id,
                fencing_token=tok,
                tx_id=kernel.TxId("tx-expire-before-auth"),
                expired_at=kernel.format_utc_seconds(future_dt),
            ),
            reclaimer_clock=future_clock,
            actor=peer_actor,
        )
        assert exp_res.status == "expired"
        rec_path = world["paths"].responsibilities_dir / f"{acq.value}.json"
        rec_data = storage.read_json_limited(rec_path, max_bytes=262_144, record_type="local_responsibility")
        rec_data["created_at"] = past_utc
        rec_data["updated_at"] = past_utc
        storage.atomic_replace_json(rec_path, rec_data, max_bytes=262_144)
    elif cut == "before_auth_valid_lease":
        # Crash BEFORE AuthorizeLaunch while bounded lease is STILL VALID (zero peer intervention!):
        # restarted daemon MUST resume AuthorizeLaunch for the verified incumbent claim and run it to succeeded!
        pass
    elif cut == "before_auth_expired_no_peer":
        # Crash BEFORE AuthorizeLaunch and restart AFTER the bounded lease has ALREADY expired,
        # with ZERO peer intervention: restarted daemon must NOT loop AuthorizeLaunch and must route
        # the expired unlaunched claim through fenced expire_prelaunch -> settle -> re-claim -> succeeded!
        lease_path = store.layout.task_lease_file(task_id, tok)
        lease_data = storage.read_json_limited(lease_path, max_bytes=65_536, record_type="task_lease")
        lease_data["lease"]["renewed_at"] = past_utc
        lease_data["lease"]["lease_expires_at"] = past_utc
        storage.atomic_replace_json(lease_path, lease_data, max_bytes=65_536)
    else:
        # Crash AFTER shared AuthorizeLaunch commits and BEFORE local MarkLaunchAuthorized commits:
        # shared state is holder_bound with launch_id, while local record stays AUTH_PENDING without launch_id!
        lid = kernel.LaunchId("lnch-crash-after-auth-cut")
        auth_res = store.authorize_launch(
            AuthorizeLaunchRequest(
                task_id=task_id,
                tx_id=kernel.TxId("tx-auth-after-cut"),
                attempt_id=att_id,
                fencing_token=tok,
                machine_name=world["machine_name"],
                acquisition_id=acq,
                launch_id=lid,
                expected_task_rev=kernel.ExpectedRevision(claim_res.task.rev),
                caller_clock=_clock_obs("obs-auth-after-cut"),
            ),
            actor=agent_actor,
        )
        assert auth_res.status == "authorized"
        # Backdate AUTH_PENDING timestamps past handoff timeout so restarted daemon seals immediately.
        rec_path = world["paths"].responsibilities_dir / f"{acq.value}.json"
        rec_data = storage.read_json_limited(rec_path, max_bytes=262_144, record_type="local_responsibility")
        rec_data["created_at"] = past_utc
        rec_data["updated_at"] = past_utc
        storage.atomic_replace_json(rec_path, rec_data, max_bytes=262_144)

    proc, inst, _log = _spawn_agent(world)
    try:
        _wait_agent_active(world, inst, proc)
        _wait_until(
            lambda: (
                (
                    (rec := ledger.get_responsibility(acq)) is None
                    or (rec.state is machine.LocalResponsibilityState.SHARED_SETTLED and not rec.capacity_held)
                )
                and ledger.observe_readonly().held_cpu_slots == 0
            ),
            desc=f"{cut}: crashed AUTH_PENDING settled and capacity released",
        )
        # Unstarted crashed attempt settled cleanly (failed or re-queued/succeeded, never stranded with active claim).
        _wait_until(
            lambda: _read_task(world, task_id).phase in {"succeeded", "failed", "cancelled"},
            desc=f"{cut}: converged without stranding",
        )
        final_snap = _read_task(world, task_id)
        assert final_snap.active_claim is None
        if cut in {"before_auth_valid_lease", "before_auth_expired_no_peer"}:
            assert final_snap.phase == "succeeded"
            assert int(marker.read_text().strip()) == 1
        _stop_agent_clean(world, proc)
    finally:
        _terminate_proc(proc)


def test_li05_crash_between_process_creation_and_registration_no_duplicate_launch(persistent_base: Path) -> None:
    """Deterministic crash between process creation/intent.json and registration.json never spawns a second process."""
    world = _setup_world(persistent_base, name="li05-pre-reg-cut")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=False)
    store: project.ProjectStore = world["store"]
    ledger = machine.CapacityLedger(world["paths"], runtime_id=world["ident"].runtime_id, runtime_generation=1)
    acq = kernel.AcquisitionId("acq-li05-prereg")
    claim_tx = kernel.TxId("tx-claim-prereg")
    lid = kernel.LaunchId("lnch-li05-prereg")
    agent_actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=world["machine_name"],
        runtime_id=world["ident"].runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=world["reg_gen"],
    )
    local_caps = (
        kernel.PrincipalCapabilities.MUTATE_CAPACITY
        | kernel.PrincipalCapabilities.SPAWN_RUNNER
        | kernel.PrincipalCapabilities.SEND_SIGNAL
        | kernel.PrincipalCapabilities.CLEANUP_RECEIPT
        | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    )

    ledger.run_cold_start_census(blocking=True)
    ledger.initialize_preemptible_lease_slot(capabilities=local_caps, blocking=True)
    reg_rev = machine.ProjectRegistry(world["paths"]).load_snapshot().revision
    res_out = ledger.reserve_provisional(
        machine.ProvisionalReserveRequest(
            project_id=world["project_id"],
            shared_root=world["shared_root"],
            machine_name=world["machine_name"],
            binding_generation=world["reg_gen"],
            task_id=task_id,
            group_name=None,
            lane=kernel.Lane.CPU,
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=reg_rev,
            acquisition_id=acq,
        ),
        capabilities=local_caps,
        blocking=True,
    )
    assert res_out.record is not None
    gate_out = ledger.commit_send_gate(
        acq,
        kernel.ExpectedRevision(kernel.Revision(res_out.record.rev)),
        capabilities=local_caps,
        tx_id=claim_tx,
        epoch=kernel.Epoch(1),
        request_id=kernel.RequestId("req-claim-prereg"),
        blocking=True,
    )
    assert gate_out.record is not None
    claim_res = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=claim_tx,
            machine_name=world["machine_name"],
            acquisition_id=acq,
            assigned_cpus=1,
            authority_mode=kernel.AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs("obs-claim-prereg"),
        ),
        actor=agent_actor,
    )
    assert claim_res.status == "committed" and claim_res.task is not None and claim_res.task.active_claim is not None
    att_id = claim_res.task.active_claim.attempt_id
    tok = claim_res.task.active_claim.fencing_token
    auth_pend = ledger.apply_transition(
        acq,
        kernel.ExpectedRevision(kernel.Revision(gate_out.record.rev)),
        machine.MarkClaimCommitted(
            attempt_id=att_id,
            attempt_number=1,
            fencing_token=tok,
            claim_tx_id=claim_tx,
        ),
        capabilities=local_caps,
        blocking=True,
    )
    assert auth_pend.record is not None
    auth_res = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=kernel.TxId("tx-auth-prereg"),
            attempt_id=att_id,
            fencing_token=tok,
            machine_name=world["machine_name"],
            acquisition_id=acq,
            launch_id=lid,
            expected_task_rev=kernel.ExpectedRevision(claim_res.task.rev),
            caller_clock=_clock_obs("obs-auth-prereg"),
        ),
        actor=agent_actor,
    )
    assert auth_res.status == "authorized"
    storage.ensure_directory(attempt_evidence_dir(world["runtime_root"], world["project_id"], att_id))
    auth_ok = ledger.apply_transition(
        acq,
        kernel.ExpectedRevision(kernel.Revision(auth_pend.record.rev)),
        machine.MarkLaunchAuthorized(lid, evidence_dir_created=True),
        capabilities=local_caps,
        blocking=True,
    )
    assert auth_ok.record is not None

    # Cut right between process creation (intent.json + consume_launch) and registration.json:
    # guardian writes marker=1 and exits BEFORE writing registration.json!
    seed = RunnerClaimantSeed(
        runtime_id=world["ident"].runtime_id,
        project_id=world["project_id"],
        binding_gen=world["reg_gen"],
        acquisition_id=acq,
        task_id=task_id,
        attempt_id=att_id,
        attempt_number=1,
        fencing_token=tok,
        launch_id=lid,
    )
    gate_port = ProjectRunnerLaunchGatePort(
        shared_root=world["shared_root"],
        runtime_root=world["runtime_root"],
        machine_name=world["machine_name"],
        store=store,
    )

    def _crash_before_registration_builder(*_args: Any) -> tuple[str, ...]:
        crash_script = (
            "from pathlib import Path\n"
            f"p = Path({os.fspath(marker)!r})\n"
            "prev = int(p.read_text()) if p.exists() else 0\n"
            "p.write_text(str(prev + 1))\n"
            "raise SystemExit(0)\n"
        )
        return (sys.executable, "-c", crash_script)

    # Simulate crash strictly between process creation (Popen) and registration.json persistence.
    import qqtools.plugins.qexp.execution.runner as _runner_mod

    orig_write_reg = _runner_mod.write_registration

    def _crash_at_registration(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("simulated_crash_before_registration")

    _runner_mod.write_registration = _crash_at_registration  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="simulated_crash_before_registration"):
            run_attempt(
                machine_root=world["runtime_root"],
                seed=seed,
                gate_port=gate_port,
                guardian_command_builder=_crash_before_registration_builder,
            )
    finally:
        _runner_mod.write_registration = orig_write_reg  # type: ignore[assignment]

    _wait_until(lambda: marker.is_file() and int(marker.read_text().strip()) == 1, desc="spawned process ran once")
    assert (attempt_evidence_dir(world["runtime_root"], world["project_id"], att_id) / "intent.json").is_file()
    assert not (
        attempt_evidence_dir(world["runtime_root"], world["project_id"], att_id) / "registration.json"
    ).is_file()

    # Duplicate runner replay with identical launch_id MUST NOT spawn a second process!
    replay = run_attempt(
        machine_root=world["runtime_root"],
        seed=seed,
        gate_port=gate_port,
        guardian_command_builder=_crash_before_registration_builder,
    )
    assert replay.status != "completed"
    assert int(marker.read_text().strip()) == 1

    # Restarted real daemon never spawns a duplicate for the crashed pre-registration launch.
    proc, inst, _log = _spawn_agent(world)
    try:
        _wait_agent_active(world, inst, proc)
        time.sleep(0.5)
        assert int(marker.read_text().strip()) == 1
        _stop_agent_clean(world, proc)
    finally:
        _terminate_proc(proc)


def test_li06_terminal_publication_is_idempotent(persistent_base: Path) -> None:
    """Real daemon SIGKILL at exit boundary + restarted publication + replay stays idempotently terminal."""
    world = _setup_world(persistent_base, name="li06-terminal-idem")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True)
    store: project.ProjectStore = world["store"]

    proc1, inst1, _log1 = _spawn_agent(world)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        snap = _read_task(world, task_id)
        assert snap.active_claim is not None
        att_id = snap.active_claim.attempt_id
        tok = snap.active_claim.fencing_token
        workload_pid = int(marker.with_suffix(".pid").read_text().strip())

        # Crash daemon at terminal boundary before workload exits so exit.json lands while daemon is dead.
        os.kill(proc1.pid, signal.SIGKILL)
        proc1.wait(timeout=5.0)
        marker.with_suffix(".finish").write_text("go\n")
        _wait_until(lambda: not _pid_alive(workload_pid), desc="workload exited while agent dead")
        _wait_until(
            lambda: read_exit(world["runtime_root"], world["project_id"], att_id) is not None,
            desc="exit.json written before restart",
        )

        # Restart daemon: publishes terminal state cleanly and retires local responsibility.
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        _wait_until(lambda: _read_task(world, task_id).phase == "succeeded", desc="terminal published after restart")
        _stop_agent_clean(world, proc2)

        # 1) Exact-tx_id replay of the committed terminal decision returns status == "replayed".
        settled = _read_task(world, task_id)
        term_decisions = [
            rec
            for rec in settled.tx_decisions.hot.values()
            if rec.op_kind == "terminal_attempt" and rec.outcome == "committed"
        ]
        assert len(term_decisions) == 1
        agent_actor = kernel.VerifiedActor.for_principal(
            kernel.PrincipalKind.LIVE_AGENT,
            machine_name=world["machine_name"],
            runtime_id=world["ident"].runtime_id,
            executor_epoch=kernel.Epoch(2),
            registration_generation=world["reg_gen"],
        )
        exact_replay = store.commit_terminal(
            CommitTerminalRequest(
                task_id=task_id,
                attempt_id=att_id,
                fencing_token=tok,
                terminal_phase="succeeded",
                tx_id=term_decisions[0].tx_id,
                completed_at=settled.phase_changed_at,
                exit_code=0,
                termination_result="succeeded",
                reason="succeeded",
            ),
            actor=agent_actor,
        )
        assert exact_replay.status == "replayed"
        assert _read_task(world, task_id).phase == "succeeded"

        # 2) A distinct duplicate tx_id fails closed with ConflictError("no_active_claim") without mutating state.
        with pytest.raises(kernel.ConflictError) as exc_info:
            store.commit_terminal(
                CommitTerminalRequest(
                    task_id=task_id,
                    attempt_id=att_id,
                    fencing_token=tok,
                    terminal_phase="succeeded",
                    tx_id=kernel.TxId("tx-term-li06-dup-replay"),
                    completed_at=_utc_now(),
                    exit_code=0,
                ),
                actor=agent_actor,
            )
        assert exc_info.value.code == "no_active_claim"
        assert _read_task(world, task_id).phase == "succeeded"
        assert int(marker.read_text().strip()) == 1
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


def test_li06_crash_during_terminal_publication_is_idempotent(persistent_base: Path) -> None:
    """Live crash inside worker right after durable CommitTerminalAttempt commits and before response/local settle."""
    import textwrap

    world = _setup_world(persistent_base, name="li06-mid-terminal")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True)
    store: project.ProjectStore = world["store"]
    ledger = machine.CapacityLedger(world["paths"], runtime_id=world["ident"].runtime_id, runtime_generation=1)

    # Inject live worker fault hook: lets ExecutionLifecycleService.commit_terminal durably commit, records the
    # committed (tx_id, completed_at), then SIGKILLs the parent agent daemon + os._exit(137) BEFORE returning!
    fault_site = world["root"] / "fault_term_site"
    fault_site.mkdir(parents=True, exist_ok=True)
    commit_log = world["root"] / "committed-term.txt"
    (fault_site / "sitecustomize.py").write_text(
        textwrap.dedent(
            """
            import os, signal, sys
            if os.environ.get("QEXP_KILL_AFTER_COMMIT_TERMINAL") == "1" and "--mode" in sys.argv:
                from qqtools.plugins.qexp.project import execution_lifecycle as _el
                _orig_commit = _el.ExecutionLifecycleService.commit_terminal
                def _fault_commit_terminal(self, req, *args, **kwargs):
                    out = _orig_commit(self, req, *args, **kwargs)
                    if out.status == "committed":
                        log_path = os.environ.get("QEXP_COMMIT_TERM_LOG")
                        if log_path and out.decision is not None:
                            ts = out.task.phase_changed_at if out.task is not None else ""
                            with open(log_path, "w", encoding="utf-8") as fp:
                                fp.write(f"{out.decision.tx_id.value}\\n{ts}\\n")
                        try:
                            os.kill(os.getppid(), signal.SIGKILL)
                        except OSError:
                            pass
                        os._exit(137)
                    return out
                _el.ExecutionLifecycleService.commit_terminal = _fault_commit_terminal
            """
        ),
        encoding="utf-8",
    )

    fault_env = {
        "PYTHONPATH": f"{fault_site}{os.pathsep}{_SRC_ROOT}",
        "QEXP_KILL_AFTER_COMMIT_TERMINAL": "1",
        "QEXP_COMMIT_TERM_LOG": os.fspath(commit_log),
    }
    proc1, inst1, _log1 = _spawn_agent(world, extra_env=fault_env)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        snap = _read_task(world, task_id)
        assert snap.active_claim is not None
        acq = snap.active_claim.acquisition_id
        att_id = snap.active_claim.attempt_id
        tok = snap.active_claim.fencing_token

        # Release workload so the live daemon + worker execute CommitTerminalAttempt and crash mid-publication!
        marker.with_suffix(".finish").write_text("go\n")
        _wait_until(
            lambda: proc1.poll() is not None and commit_log.is_file(),
            desc="live worker committed terminal and SIGKILLed daemon before response",
        )
        assert proc1.returncode == -signal.SIGKILL
        assert _read_task(world, task_id).phase == "succeeded"
        rec_mid = ledger.get_responsibility(acq)
        assert rec_mid is not None and rec_mid.state is not machine.LocalResponsibilityState.SHARED_SETTLED

        lines = commit_log.read_text(encoding="utf-8").splitlines()
        term_tx = kernel.TxId(lines[0])
        completed_ts = lines[1]

        # Restarted daemon (clean env, no fault hook) observes already-committed terminal state, settles local
        # responsibility, and releases capacity idempotently without re-launching!
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        _wait_until(
            lambda: (
                (
                    (rec := ledger.get_responsibility(acq)) is None
                    or (rec.state is machine.LocalResponsibilityState.SHARED_SETTLED and not rec.capacity_held)
                )
                and ledger.observe_readonly().held_cpu_slots == 0
            ),
            desc="restarted daemon settled mid-publication local responsibility",
        )
        _stop_agent_clean(world, proc2)

        # Replaying exact committed terminal tx_id returns status == "replayed".
        agent_actor = kernel.VerifiedActor.for_principal(
            kernel.PrincipalKind.LIVE_AGENT,
            machine_name=world["machine_name"],
            runtime_id=world["ident"].runtime_id,
            executor_epoch=kernel.Epoch(2),
            registration_generation=world["reg_gen"],
        )
        replay = store.commit_terminal(
            CommitTerminalRequest(
                task_id=task_id,
                attempt_id=att_id,
                fencing_token=tok,
                terminal_phase="succeeded",
                tx_id=term_tx,
                completed_at=completed_ts,
                exit_code=0,
                termination_result="succeeded",
                reason="succeeded",
            ),
            actor=agent_actor,
        )
        assert replay.status == "replayed"
        assert _read_task(world, task_id).phase == "succeeded"
        assert int(marker.read_text().strip()) == 1
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


def test_li07_cold_start_and_dynamic_bindings_isolate_identity(persistent_base: Path) -> None:
    world_a = _setup_world(persistent_base, name="li07-a", project_id_str="proj-li07-a")
    # Create a second independent project bound to the SAME machine runtime!
    proj_b_shared = persistent_base / "li07-b" / "project" / ".qexp"
    proj_b_work = persistent_base / "li07-b" / "work"
    proj_b_shared.mkdir(parents=True, exist_ok=True)
    proj_b_work.mkdir(parents=True, exist_ok=True)
    proj_b_id = kernel.ProjectId("proj-li07-b")
    reg_gen_b = kernel.Incarnation("inc-li07-b-0001")
    store_b = project.ProjectStore(proj_b_shared, storage=storage.DurableStore(), require_class_a_for_multiwriter=True)
    cli_actor = _cli_actor(world_a["machine_name"])
    store_b.initialize_project(actor=cli_actor, project_id=proj_b_id)
    cat_b = store_b.reader.read_scope_fence(kernel.ScopeKey("ready:catalog"))
    assert cat_b is not None
    with (
        store_b.locks.shared(store_b.locks.schema_key(), create=False),
        store_b.locks.exclusive(store_b.locks.scope_key(kernel.ScopeKey("ready:catalog"))),
    ):
        store_b.commit_scope_rebuild(
            CommitScopeRebuildRequest(
                scope_key=kernel.ScopeKey("ready:catalog"),
                expected_rev=kernel.ExpectedRevision(cat_b.rev),
                tx_id=kernel.TxId(f"rebuild-catb-{secrets.token_hex(6)}"),
                covered_rev=cat_b.rev.value + 1,
                domain_meta={"owner_keys_digest": storage.canonical_json_digest([])},
                updated_at=_NOW_UTC,
            ),
            actor=cli_actor,
        )
    store_b.write_mount_qualification(
        MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=os.fspath(proj_b_shared),
            qualified_at=_NOW_UTC,
            endpoints=("node-a", "node-b"),
            report_digest=kernel.Digest("b" * 64),
            checks=tuple((check_name, True) for check_name in sorted(REQUIRED_CLASS_A_CHECKS)),
        ),
        actor=cli_actor,
    )
    host_id, _boot_id, _pid_ns, _pid, _ticks = current_process_identity_parts()
    store_b.register_machine(
        RegisterMachineRequest(
            machine_name=world_a["machine_name"],
            runtime_id=world_a["ident"].runtime_id,
            shared_root=proj_b_shared,
            host_id=host_id,
            registration_generation=reg_gen_b,
        ),
        actor=cli_actor,
    )
    world_b = {
        **world_a,
        "shared_root": proj_b_shared,
        "workdir": proj_b_work,
        "store": store_b,
        "project_id": proj_b_id,
        "reg_gen": reg_gen_b,
    }

    marker_a = world_a["root"] / "marker-a"
    marker_b = world_a["root"] / "marker-b"
    tid_a = _submit_workload(world_a, marker=marker_a, should_wait=False, task_name="job-a")

    proc, inst, _log = _spawn_agent(world_a, available_gpus=())
    try:
        _wait_agent_active(world_a, inst, proc)
        _wait_until(lambda: _read_task(world_a, tid_a).phase == "succeeded", desc="project A task succeeded")

        # Dynamically register Project B while agent is already running!
        machine.ProjectRegistry(world_a["paths"]).upsert_binding(
            machine.ProjectBinding(
                project_id=proj_b_id,
                shared_root=os.fspath(proj_b_shared),
                machine_name=world_a["machine_name"],
                enabled=True,
                binding_generation=reg_gen_b,
                runtime_id=world_a["ident"].runtime_id,
                runtime_root=os.fspath(world_a["paths"].root),
            )
        )
        tid_b = _submit_workload(world_b, marker=marker_b, should_wait=False, task_name="job-b")
        _wait_until(lambda: _read_task(world_b, tid_b).phase == "succeeded", desc="dynamic project B task succeeded")
        assert int(marker_a.read_text().strip()) == 1
        assert int(marker_b.read_text().strip()) == 1
        _stop_agent_clean(world_a, proc)
    finally:
        _terminate_proc(proc)


def test_li08_offline_cancellation_is_honored(persistent_base: Path) -> None:
    world = _setup_world(persistent_base, name="li08-offline-cancel")
    marker = world["root"] / "launch-count"
    task_id = _submit_workload(world, marker=marker, should_wait=True)

    proc1, inst1, _log1 = _spawn_agent(world)
    proc2: subprocess.Popen[bytes] | None = None
    try:
        _wait_agent_active(world, inst1, proc1)
        _wait_until(lambda: marker.is_file() and marker.with_suffix(".pid").is_file(), desc="workload started")
        workload_pid = int(marker.with_suffix(".pid").read_text().strip())
        _stop_agent_clean(world, proc1)

        # Cancel the running task while agent is offline.
        store: project.ProjectStore = world["store"]
        proj_sink = ProjectionSinkImpl(
            store, default_actor=_cli_actor(), storage=storage.DurableStore(), locks=store.locks
        )
        store_with_sink = project.ProjectStore(
            world["shared_root"],
            storage=storage.DurableStore(),
            projection_sink=proj_sink,
            require_class_a_for_multiwriter=False,
        )
        frozen = task_ops.collect_frozen_targets(
            world["shared_root"], (task_id.value,), runtime_root=world["runtime_root"], project_id=world["project_id"]
        )
        cancel_res = task_ops.cancel_tasks(
            world["shared_root"],
            frozen,
            options=task_ops.CommandStoreOptions(
                actor=_cli_actor(), store=store_with_sink, require_class_a_for_multiwriter=False
            ),
        )
        assert cancel_res.applied_count == 1

        # Restart agent: honors offline cancel by terminating workload and settling task to cancelled.
        proc2, inst2, _log2 = _spawn_agent(world)
        _wait_agent_active(world, inst2, proc2)
        _wait_until(lambda: _read_task(world, task_id).phase == "cancelled", desc="offline cancel honored")
        _wait_until(lambda: not _pid_alive(workload_pid), desc="cancelled workload terminated")
        _stop_agent_clean(world, proc2)
    finally:
        marker.with_suffix(".finish").write_text("go\n")
        _terminate_proc(proc1)
        _terminate_proc(proc2)


@pytest.mark.parametrize("global_mode", ["on_demand", "daemon"])
def test_global_idle_policy_uses_machine_global_config(persistent_base: Path, global_mode: str) -> None:
    world = _setup_world(persistent_base, name=f"idle-{global_mode}", agent_mode=global_mode)
    proc, inst, _log = _spawn_agent(world)
    try:
        _wait_agent_active(world, inst, proc)
        if global_mode == "on_demand":
            _wait_until(lambda: proc.poll() is not None, desc="on_demand agent exits when idle")
            assert proc.returncode == 0
            rec = world["lifecycle"].read_lifecycle_readonly()
            assert rec is not None and rec.state == "STOPPED"
        else:
            time.sleep(0.5)
            assert proc.poll() is None, "daemon agent must stay alive when idle"
            _stop_agent_clean(world, proc)
    finally:
        _terminate_proc(proc)
